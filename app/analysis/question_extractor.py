"""Stage A1: Independent hierarchical question inventory extraction.

Builds a complete, versioned, immutable QuestionInventoryV4 strictly from the
question paper NormalizedDocument + original question-paper visual evidence.
Never receives student answer content.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.analysis.mmd_parser import (
    clean_multiline_identifier,
    extract_math_expressions,
    normalize_unicode_preserving_math,
    parse_identifier,
    parse_section_header_metadata,
)
from app.analysis.schemas_v4 import (
    DocumentBlock,
    MarksAllocationStatus,
    MCQOption,
    NormalizedDocument,
    QuestionInventoryV4,
    QuestionType,
    QuestionUnit,
    SourceRegionV4,
    TypedImageAsset,
)
from app.analysis.schemas_v4_2 import EvidenceCharacteristics, ExaminationSection
from app.analysis.visual_verifier import VisualVerifier

_ROMAN_SEQ = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]
_IMAGE_TAG_RE = re.compile(r"\[\[IMAGE:([^\]]+)\]\]")

# MCQ option line: "a) text", "(a) text", "(a)[[IMAGE:...]]"
_MCQ_LINE_RE = re.compile(
    r"^\s*(?:\(([a-e])\)|([a-e])\))\s*(.*)$",
    re.IGNORECASE,
)

# Inline multi-options on one line: "a) 11.25 KJ   b) 18 KJ   c) 22.5 KJ   d) 15 KJ"
_INLINE_OPTION_SPLIT_RE = re.compile(
    r"(?:^|\s+)(?:\(([a-e])\)|([a-e])\))\s*",
    re.IGNORECASE,
)

# Subquestion line: "a) State...", "(b) Give reason...", "i) Define..."
_SUBQ_LINE_RE = re.compile(
    r"^\s*(?:\(([a-h])\)|([a-h])\))\s+(.+)$",
    re.IGNORECASE,
)

_MARKS_RE = re.compile(r"^\s*\[?\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)?\s*\]?\s*$", re.IGNORECASE)
_INLINE_MARKS_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*(?:marks?|m)?\s*\]\s*$", re.IGNORECASE)


def _strip_image_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _IMAGE_TAG_RE.sub("", text or "")).strip()


def _extract_tag_names(text: str) -> list[str]:
    return list(dict.fromkeys(_IMAGE_TAG_RE.findall(text or "")))


def _parse_marks(raw: str) -> float | None:
    cleaned = normalize_unicode_preserving_math(raw).strip()
    m = _MARKS_RE.match(cleaned)
    if not m:
        return None
    try:
        val = float(m.group(1))
        return val if val >= 0 else None
    except ValueError:
        return None


def _looks_like_mcq(stem_lines: list[str], option_candidates: list[tuple[str, str]], marks: float | None) -> bool:
    """Generic structural classifier distinguishing MCQ options from multipart subquestions."""
    if not option_candidates:
        return False
    labels = [lbl.lower() for lbl, _ in option_candidates]
    unique_labels = set(labels)
    stem = " ".join(stem_lines).lower()

    # Graphical options (images directly inside (a), (b), (c), (d)) are almost always MCQs
    graphical_count = sum(1 for _, body in option_candidates if "[[IMAGE:" in body)
    if graphical_count >= 2:
        return True

    # Strong MCQ linguistic/structural signals
    mcq_cues = (
        "which of the following",
        "choose the correct",
        "select the correct",
        "multiple choice",
        "correct option",
        "correct answer",
    )
    if any(cue in stem for cue in mcq_cues):
        return True

    # 3+ options (a/b/c or a/c/d or a/b/c/d) with short option bodies
    if len(unique_labels) >= 3:
        avg_len = sum(len(_strip_image_tags(body)) for _, body in option_candidates) / max(len(option_candidates), 1)
        if avg_len < 120:
            return True

    # Stem ends with linking verb ("is", "are", "equals", "will be") + 1 mark + letter options
    if marks is not None and marks <= 1.0 and len(unique_labels) >= 2:
        stem_clean = _strip_image_tags(" ".join(stem_lines)).strip()
        if re.search(r"\b(is|are|equals|was|were|be)\s*:?\s*$", stem_clean, re.IGNORECASE):
            return True

    return False


def _extract_options_from_lines(
    lines: list[str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """Split content lines into (stem_lines, [(label, raw_body), ...])."""
    stem_lines: list[str] = []
    options: list[tuple[str, str]] = []
    in_options = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        # Handle multiple inline options on a single line (e.g., "(c)[[IMAGE:...]] (d)[[IMAGE:...]]")
        inline_matches = list(_INLINE_OPTION_SPLIT_RE.finditer(line))
        if len(inline_matches) >= 2:
            # Check if there's prefix text before the first option
            first_start = inline_matches[0].start()
            if first_start > 0 and not in_options:
                prefix = line[:first_start].strip()
                if prefix:
                    stem_lines.append(prefix)
            in_options = True
            for idx, m in enumerate(inline_matches):
                lbl = (m.group(1) or m.group(2)).lower()
                val_start = m.end()
                val_end = inline_matches[idx + 1].start() if idx + 1 < len(inline_matches) else len(line)
                options.append((lbl, line[val_start:val_end].strip()))
            continue

        m = _MCQ_LINE_RE.match(line)
        if m:
            lbl = (m.group(1) or m.group(2)).lower()
            body = m.group(3).strip()
            in_options = True
            options.append((lbl, body))
            continue

        if in_options and options:
            # Continuation of previous option (e.g. "and 'c'." on next line)
            prev_lbl, prev_body = options[-1]
            options[-1] = (prev_lbl, (prev_body + " " + line).strip())
        else:
            stem_lines.append(line)

    return stem_lines, options


def _detect_mcq_defects(options: list[MCQOption]) -> list[str]:
    """Generically detect missing or truncated MCQ options to trigger visual verification."""
    reasons: list[str] = []
    if not options:
        return reasons
    labels = [o.label.lower() for o in options]
    # Check gaps in alphabetical sequence (e.g. a, c, d -> missing b!)
    expected_span = [chr(ord("a") + i) for i in range(ord(max(labels)) - ord("a") + 1)]
    missing = [ch for ch in expected_span if ch not in labels]
    if missing:
        reasons.append(f"Missing MCQ option(s) in OCR sequence: {', '.join(missing)}.")
    if len(options) < 4 and max(labels) in {"c", "d"} and not missing:
        reasons.append(f"MCQ has only {len(options)} options detected.")

    for opt in options:
        txt = _strip_image_tags(opt.text_verified or opt.text_raw)
        if not txt and not opt.image_assets:
            opt.is_complete = False
            reasons.append(f"MCQ option '{opt.label}' has neither text nor graphical asset.")
            continue
        # Detect truncated conjunctions like "both 'b'" or ending with "and"/"or"/","
        if re.search(r"\bboth\s+['\"(]?[a-d]['\")]?\s*$", txt, re.IGNORECASE):
            opt.is_complete = False
            reasons.append(f"MCQ option '{opt.label}' appears truncated ('both' with single choice): '{txt}'.")
        elif re.search(r"\b(and|or|,)\s*$", txt, re.IGNORECASE):
            opt.is_complete = False
            reasons.append(f"MCQ option '{opt.label}' ends abruptly with conjunction/comma: '{txt}'.")
    return reasons


def _classify_question_type(
    text: str,
    *,
    has_options: bool,
    has_diagram: bool,
    has_subquestions: bool,
    marks: float | None,
) -> QuestionType:
    if has_subquestions:
        return "multipart"
    if has_options:
        return "mcq"
    low = text.lower()
    if "assertion" in low and "reason" in low:
        return "assertion_reason"
    if "true or false" in low or "state whether true" in low:
        return "true_or_false"
    if "fill in the blank" in low or "____" in text:
        return "fill_in_the_blank"
    if any(k in low for k in ("calculate", "find the mass", "how many grams", "find the value", "compute")):
        return "numerical"
    if has_diagram or "diagram below" in low or "given below is the diagram" in low:
        return "diagram_based"
    if marks is not None and marks >= 4:
        return "long_answer"
    return "short_answer"


_SUBQUESTION_TASK_VERB_RE = re.compile(
    r"^\s*(?:prove\b|show\s+that\b|derive\b|explain\b|state\b|define\b|describe\b|"
    r"draw\b|sketch\b|construct\b|distinguish\b|compare\b|differentiate\b|justify\b|"
    r"deduce\b|verify\s+that\b|calculate\s+the\b|find\s+the\b|determine\s+the\b|write\s+down\b)",
    re.IGNORECASE,
)

_CORRUPTED_MATH_OCR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Corrupted angle/symbol OCR detected (e.g. 'z y = z z' in geometry/proof equation).",
        re.compile(r"(?:\\angle|∠|prove\s+that|show\s+that).{0,45}\bz\s*[a-z]\s*[=+\-]\s*z\s*[a-z]\b", re.IGNORECASE),
    ),
    (
        "Unexpected chemical SMILES markup inside question statement.",
        re.compile(r"<\s*smiles\s*>", re.IGNORECASE),
    ),
    (
        "Suspicious angle OCR token ('z y' or 'z z' adjacent to \\angle).",
        re.compile(r"\\angle\s*[a-z]\s*[+\-=]\s*z\s+[a-z]", re.IGNORECASE),
    ),
)

_SECTION_INSTRUCTION_RE = re.compile(
    r"^\s*(?:choose\s+the\s+correct|select\s+the\s+correct|tick\s+the\s+correct|"
    r"attempt\s+any|answer\s+any|answer\s+all|all\s+questions\s+are\s+compulsory|"
    r"each\s+question\s+carries|multiple\s+choice|note\s*:|instructions?\s*:)",
    re.IGNORECASE,
)
_STANDALONE_OR_RE = re.compile(r"^\s*[-—–*\s]*\bOR\b[-—–*\s]*$", re.IGNORECASE)


def _strip_latex_style_wrappers(text: str) -> str:
    s = text or ""
    for _ in range(3):
        new_s = re.sub(r"\\(?:boldsymbol|mathbf|mathrm|mathit|text|operatorname)\s*\{([^{}]*)\}", r"\1", s)
        if new_s == s:
            break
        s = new_s
    return re.sub(r"\s+", " ", s)


def _detect_question_fidelity_warnings(text: str, *, is_chemistry: bool = False) -> list[str]:
    warnings: list[str] = []
    txt = text or ""
    stripped = _strip_latex_style_wrappers(txt)
    for msg, pat in _CORRUPTED_MATH_OCR_PATTERNS:
        if "SMILES" in msg and is_chemistry:
            continue
        if pat.search(txt) or pat.search(stripped):
            warnings.append(msg)
    # Check unbalanced inline LaTeX delimiters \( ... \)
    if txt.count("\\(") != txt.count("\\)"):
        warnings.append("Unbalanced LaTeX inline math delimiters '\\(' / '\\)' in OCR text.")
    return warnings


def _build_evidence_characteristics(
    unit: QuestionUnit,
    *,
    is_chemistry: bool = False,
) -> dict[str, Any]:
    """Compute decoupled EvidenceCharacteristics separately from question_type."""
    combined = f"{unit.shared_context} {unit.question_text_verified or unit.question_text_raw}".strip()
    low = combined.lower()
    has_diagram_ref = bool(unit.image_assets) or any(
        cue in low
        for cue in (
            "in the given figure",
            "given figure",
            "adjacent figure",
            "adjoining figure",
            "diagram below",
            "given below is the diagram",
            "following figure",
        )
    )
    requires_proof = any(
        cue in low for cue in ("prove that", "show that", "hence prove", "deduce that", "verify that")
    )
    requires_calc = any(
        cue in low
        for cue in (
            "calculate",
            "find the value",
            "find the probability",
            "what is the probability",
            "find the mass",
            "how many",
            "annual income",
            "sale proceeds",
            "return percentage",
            "dividend",
            "compute",
            "evaluate",
            "solve for",
        )
    )
    requires_student_diag = any(
        cue in low
        for cue in ("draw a", "sketch a", "construct a", "plot the", "draw the diagram", "labelled diagram")
    )
    has_math = bool(unit.math_expressions) or bool(
        re.search(r"(?:\\angle|\\frac|\\triangle|∠|°|₹|Δ|≤|≥|≠|\$[^$]+\$)", combined)
    )
    has_table = any(
        r.block_ids and "tbl" in " ".join(r.block_ids).lower() for r in unit.question_source_regions
    )
    if unit.question_type == "mcq":
        resp_type = "mcq"
    elif requires_proof:
        resp_type = "mathematical_proof"
    elif unit.question_type == "numerical" or (requires_calc and not has_diagram_ref):
        resp_type = "numerical"
    elif unit.question_type == "diagram_based":
        resp_type = "diagram_based"
    elif unit.question_type == "fill_in_the_blank":
        resp_type = "fill_in_blank"
    elif unit.question_type == "long_answer":
        resp_type = "long_answer"
    elif unit.question_type == "short_answer":
        resp_type = "short_answer"
    else:
        resp_type = "unknown"

    fidelity_warns = _detect_question_fidelity_warnings(combined, is_chemistry=is_chemistry)
    if unit.visual_verification_used and not fidelity_warns:
        fidelity = "verified"
    elif fidelity_warns:
        fidelity = "corrupted_ocr_suspected"
    else:
        fidelity = "ocr_unverified"

    ec = EvidenceCharacteristics(
        response_type=resp_type,  # type: ignore[arg-type]
        requires_diagram_interpretation=has_diagram_ref,
        requires_student_diagram=requires_student_diag,
        contains_mathematical_notation=has_math,
        contains_table=has_table,
        requires_calculation=requires_calc,
        requires_proof=requires_proof,
        requires_multiple_steps=bool(
            requires_proof or requires_calc or (unit.max_marks is not None and unit.max_marks >= 2.0)
        ),
        has_shared_context=bool(unit.shared_context),
        has_internal_choice=bool(unit.is_optional or unit.choice_group_id),
        question_fidelity=fidelity,  # type: ignore[arg-type]
        fidelity_warnings=fidelity_warns,
    )
    return ec.model_dump()


def _is_mcq_option_group(
    *,
    stem_text: str,
    candidate_items: list[tuple[str, str, float | None, bool]],
    section_hint: str,
    section_instructions: str,
    parent_marks: float | None,
) -> bool:
    """Context-aware structural classifier distinguishing MCQ options from genuine subquestions.

    Each tuple in candidate_items is (label_lower, body_text, inline_marks, has_image).
    NEVER assumes uppercase = MCQ or lowercase = subquestion.
    """
    if len(candidate_items) < 2:
        return False

    labels = [lbl for lbl, _, _, _ in candidate_items]
    unique_labels = list(dict.fromkeys(labels))
    # Roman numerals (i, ii, iii, iv) are subquestions unless explicitly graphical MCQ
    if all(lbl in {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii"} for lbl in unique_labels) and "ii" in unique_labels:
        return False
    # Must be alphabetic labels starting near a..e
    if not all(len(lbl) == 1 and "a" <= lbl <= "e" for lbl in unique_labels):
        return False

    # If ANY candidate item has its own explicit [marks] tag (e.g. "(A) Prove... [3]"), these are subquestions!
    if any(m is not None for _, _, m, _ in candidate_items):
        return False

    # If bodies start with multi-part analytical task verbs (e.g., "(A) Prove that...", "(B) Deduce..."), subquestions!
    task_verb_hits = sum(
        1 for _, body, _, _ in candidate_items if _SUBQUESTION_TASK_VERB_RE.match(_strip_image_tags(body))
    )
    if task_verb_hits >= 2 or (len(unique_labels) <= 2 and task_verb_hits >= 1):
        return False

    # Graphical options (2+ images inside a/b/c/d) -> MCQ
    if sum(1 for _, _, _, has_img in candidate_items if has_img) >= 2:
        return True

    sec_low = f"{section_hint} {section_instructions}".lower()
    stem_low = (stem_text or "").lower()
    mcq_section = section_hint == "mcq" or any(
        cue in sec_low
        for cue in ("choose the correct", "multiple choice", "tick the correct", "select the correct", "correct option", "mcq")
    )
    mcq_stem = any(
        cue in stem_low
        for cue in ("which of the following", "choose the correct", "select the correct", "correct option", "multiple choice")
    )

    if mcq_section and len(unique_labels) >= 3:
        return True
    if mcq_stem and len(unique_labels) >= 2:
        return True

    # 3+ sequential options (a,b,c[,d]) with concise non-imperative option bodies -> MCQ
    expected_prefix = [chr(ord("a") + i) for i in range(len(unique_labels))]
    is_sequential = sorted(unique_labels) == expected_prefix or ("a" in unique_labels and "c" in unique_labels and len(unique_labels) >= 3)
    avg_len = sum(len(_strip_image_tags(body)) for _, body, _, _ in candidate_items) / max(len(candidate_items), 1)
    if len(unique_labels) >= 3 and is_sequential and avg_len <= 100 and task_verb_hits == 0:
        if parent_marks is None or parent_marks <= 2.0:
            return True

    if parent_marks is not None and parent_marks <= 1.0 and len(unique_labels) >= 3 and task_verb_hits == 0:
        return True

    return False


def _infer_topics_for_unit(
    unit_text: str,
    syllabus: dict[str, Any] | None,
    *,
    subject_guess: str | None = None,
) -> list[str]:
    """Generic keyword-based topic matcher grounded strictly in this unit's own text."""
    text = (unit_text or "").lower()
    if not text:
        return []
    matched: list[str] = []

    subj_low = (subject_guess or "").strip().lower()
    is_non_physics = bool(subj_low) and "physics" not in subj_low and "science" not in subj_low

    # 1. Try matching against supplied syllabus chapters/topics ONLY when syllabus matches subject
    if isinstance(syllabus, dict) and not is_non_physics:
        for _cls, info in (syllabus.get("classes") or {}).items():
            for ch in info.get("chapters") or []:
                title = ch if isinstance(ch, str) else (ch.get("title") or "")
                ch_topics = [] if isinstance(ch, str) else list(ch.get("topics") or [])
                if not title:
                    continue
                terms = [title.lower()] + [str(t).lower() for t in ch_topics]
                for term in terms:
                    toks = [w for w in re.findall(r"[a-z]{4,}", term) if w not in {"with", "from", "into", "that", "this"}]
                    if toks and any(w in text for w in toks):
                        if title not in matched:
                            matched.append(title)
                        break

    # 2. Subject-aware broad concept tags (NEVER apply Physics tags to Mathematics!)
    if not is_non_physics:
        generic_map = [
            ("Electromagnetism", ("magnetic field", "solenoid", "electromagnet", "compass", "faraday", "lenz", "electromagnetic induction", "dc motor", "split ring", "transformer", "coil")),
            ("Calorimetry", ("calorimeter", "calorimetry", "specific heat", "latent heat", "ice", "heat absorbed", "heated from")),
            ("Machines", ("pulley", "lever", "inclined plane", "mechanical advantage", "velocity ratio")),
            ("Force, Work, Power and Energy", ("moment of force", "torque", "equilibrium", "metre rule", "centre of gravity", "centripetal", "centrifugal")),
            ("Light & Optics", ("refraction", "lens", "prism", "mirror", "focal length", "snell")),
            ("Electricity", ("ohm", "resistance", "resistor", "circuit", "voltmeter", "ammeter", "current")),
        ]
        for topic, keywords in generic_map:
            if any(k in text for k in keywords):
                if topic not in matched:
                    matched.append(topic)
    elif "math" in subj_low:
        math_map = [
            ("Probability", ("probability", "drawn at random", "dice", "prime number", "perfect square", "vowel", "disc", "sample space")),
            ("Shares and Dividends", ("shares", "dividend", "nominal value", "market value", "sale proceeds", "annual income", "quoted at")),
            ("Circles and Geometry", ("circle", "centre of the circle", "chord", "cyclic quadrilateral", "isosceles triangle", "minor arc", "subtends", "exterior angle")),
            ("Algebra", ("quadratic", "polynomial", "factorise", "linear inequation", "arithmetic progression", "geometric progression", "matrix", "matrices")),
            ("Trigonometry", ("sin", "cos", "tan", "trigonometr", "angle of elevation", "angle of depression")),
            ("Mensuration", ("cylinder", "cone", "sphere", "surface area", "volume")),
            ("Statistics", ("mean", "median", "mode", "ogive", "histogram")),
        ]
        for topic, keywords in math_map:
            if any(k in text for k in keywords):
                if topic not in matched:
                    matched.append(topic)

    return matched[:3]


def _reconcile_parent_marks(
    parent_questions: list[QuestionUnit],
    assessable_units: list[QuestionUnit],
    sections: list[ExaminationSection] | None = None,
) -> float | None:
    """Compute total exam marks at the parent/section level without double-counting optional choices."""
    by_parent: dict[str, list[QuestionUnit]] = {}
    for u in assessable_units:
        key = u.parent_question_id or u.canonical_question_id
        by_parent.setdefault(key, []).append(u)

    # First ensure every parent has its own computed marks from children if needed
    for pq in parent_questions:
        if pq.max_marks is None:
            children = by_parent.get(pq.canonical_question_id, [])
            child_marks = [c.max_marks for c in children if c.max_marks is not None]
            if child_marks:
                pq.max_marks = round(sum(child_marks), 2)

    # Section-aware aggregation when sections are present
    if sections:
        total = 0.0
        any_marks = False
        assigned_parent_ids: set[str] = set()
        parent_by_id = {pq.canonical_question_id: pq for pq in parent_questions}

        for sec in sections:
            sec_parents = [parent_by_id[qid] for qid in sec.question_ids if qid in parent_by_id]
            for sp in sec_parents:
                assigned_parent_ids.add(sp.canonical_question_id)

            sec.total_available_questions = len(sec_parents)
            if sec.required_attempt_count is not None and sec.required_attempt_count < len(sec_parents):
                if sec.marks_per_question is not None:
                    sec_total = round(sec.required_attempt_count * sec.marks_per_question, 2)
                    sec.computed_section_marks = sec_total
                    total += sec_total
                    any_marks = True
                    continue
                known = sorted([sp.max_marks for sp in sec_parents if sp.max_marks is not None])
                if len(known) >= sec.required_attempt_count:
                    sec_total = round(sum(known[: sec.required_attempt_count]), 2)
                    sec.computed_section_marks = sec_total
                    total += sec_total
                    any_marks = True
                    continue

            # Count each choice group ONCE (no double-counting OR alternatives!)
            seen_groups: set[str] = set()
            sec_sum = 0.0
            sec_any = False
            for sp in sec_parents:
                if sp.is_optional and not sp.choice_group_id:
                    continue
                if sp.choice_group_id:
                    if sp.choice_group_id in seen_groups:
                        continue
                    seen_groups.add(sp.choice_group_id)
                if sp.max_marks is not None:
                    sec_sum += sp.max_marks
                    sec_any = True
            if sec_any:
                sec.computed_section_marks = round(sec_sum, 2)
                total += sec_sum
                any_marks = True

        # Include any parents outside sections
        seen_groups_outer: set[str] = set()
        for pq in parent_questions:
            if pq.canonical_question_id in assigned_parent_ids:
                continue
            if pq.is_optional and not pq.choice_group_id:
                continue
            if pq.choice_group_id:
                if pq.choice_group_id in seen_groups_outer:
                    continue
                seen_groups_outer.add(pq.choice_group_id)
            if pq.max_marks is not None:
                total += pq.max_marks
                any_marks = True
        return round(total, 2) if any_marks else None

    total = 0.0
    any_marks = False
    seen_groups = set()
    for pq in parent_questions:
        if pq.is_optional and not pq.choice_group_id:
            continue
        if pq.choice_group_id:
            if pq.choice_group_id in seen_groups:
                continue
            seen_groups.add(pq.choice_group_id)
        if pq.max_marks is not None:
            total += pq.max_marks
            any_marks = True
    return round(total, 2) if any_marks else None


def _build_source_region(block: DocumentBlock) -> SourceRegionV4:
    return SourceRegionV4(
        document_type=block.document_type,
        document_id=block.document_id,
        page_number=block.page_number,
        line_ids=list(block.source_line_ids),
        block_ids=[block.block_id],
        bounding_box=block.bounding_box,
    )


def _extract_from_tabular_rows(
    doc: NormalizedDocument,
    asset_by_name: dict[str, TypedImageAsset],
    syllabus: dict[str, Any] | None,
) -> tuple[list[QuestionUnit], list[QuestionUnit], list[str]]:
    """Extract hierarchical QuestionUnits from structured table rows + headings."""
    parent_questions: list[QuestionUnit] = []
    assessable_units: list[QuestionUnit] = []
    warnings: list[str] = []

    active_section: str | None = None
    active_parent_id: str | None = None
    parent_map: dict[str, QuestionUnit] = {}
    table_groups: dict[str, list[DocumentBlock]] = {}
    ordered_events: list[tuple[str, Any]] = []

    for blk in doc.blocks:
        if blk.block_type == "document_header":
            continue
        if blk.block_type == "section_heading":
            pid = parse_identifier(blk.normalized_text)
            active_section = pid.section_id or blk.normalized_text.strip()
            ordered_events.append(("section", active_section))
            continue
        if blk.block_type == "question_heading":
            ordered_events.append(("heading", blk))
            continue
        if blk.block_type == "table_row":
            tid = str(blk.structural_context.get("table_id") or "tbl")
            if tid not in table_groups:
                table_groups[tid] = []
                ordered_events.append(("table", tid))
            table_groups[tid].append(blk)
            continue
        # Non-table question stems/subquestions handled in prose fallback or alongside tables
        if blk.block_type in {"question_stem", "subquestion"}:
            ordered_events.append(("prose", blk))

    active_section = None
    for ev_kind, payload in ordered_events:
        if ev_kind == "section":
            active_section = payload
            continue

        if ev_kind == "heading":
            blk: DocumentBlock = payload
            pid = parse_identifier(blk.normalized_text, active_section=active_section)
            if pid.kind == "parent" and pid.parent_id:
                active_parent_id = pid.canonical_id
                if active_parent_id not in parent_map:
                    pq = QuestionUnit(
                        question_id=f"q_{active_parent_id}",
                        original_question_label=blk.normalized_text.strip(),
                        canonical_question_id=active_parent_id,
                        parent_question_id=None,
                        section_id=active_section,
                        question_type="multipart",
                        question_text_raw=blk.raw_text.strip(),
                        question_text_verified=blk.normalized_text.strip(),
                        marks_allocation_status="unknown",
                        is_assessable=False,
                        question_source_regions=[_build_source_region(blk)],
                        source_line_ids=list(blk.source_line_ids),
                        page_numbers=[blk.page_number] if blk.page_number else [],
                    )
                    parent_map[active_parent_id] = pq
                    parent_questions.append(pq)
            continue

        if ev_kind == "table":
            rows: list[DocumentBlock] = table_groups[payload]
            # First pass over table rows: inspect col 0 labels to detect image-only roman/alpha rows
            raw_col0: list[tuple[str, list[str]]] = []
            for row_blk in rows:
                cells = row_blk.structural_context.get("cells") or []
                c0 = cells[0] if cells else ""
                c0_imgs = (row_blk.structural_context.get("cell_images") or {}).get(0, [])
                raw_col0.append((_strip_image_tags(c0), list(c0_imgs)))

            # Determine if this table is a subquestion table under active_parent_id
            # (e.g. col 0 has roman numerals or image-only labels while active_parent_id is set)
            has_explicit_parent_labels = any(
                parse_identifier(txt).kind == "parent" for txt, _ in raw_col0 if txt
            )
            is_subquestion_table = (
                active_parent_id is not None and not has_explicit_parent_labels
            )
            if not is_subquestion_table:
                # Entering a new parent-questions table resets active_parent_id
                active_parent_id = None

            # Infer sequence style (roman vs alpha) for image-only col0 cells in a subquestion table
            roman_hits = sum(1 for txt, _ in raw_col0 if txt.lower().strip("(). ") in _ROMAN_SEQ)
            use_roman = roman_hits > 0 or is_subquestion_table

            for row_idx, row_blk in enumerate(rows):
                cells = row_blk.structural_context.get("cells") or []
                cells_norm = row_blk.structural_context.get("cells_normalized") or cells
                cell_images = row_blk.structural_context.get("cell_images") or {}
                cell_lists = row_blk.structural_context.get("cell_lists") or []

                if len(cells) < 2:
                    continue

                col0_raw = cells[0]
                col0_clean = clean_multiline_identifier(_strip_image_tags(col0_raw))
                col0_imgs: list[str] = list(cell_images.get(0, []))
                content_raw = cells[1]
                content_norm = cells_norm[1] if len(cells_norm) > 1 else normalize_unicode_preserving_math(content_raw)
                content_imgs: list[str] = list(cell_images.get(1, []))
                content_list_items: list[dict[str, Any]] = cell_lists[1] if len(cell_lists) > 1 else []
                marks_val = _parse_marks(cells[2]) if len(cells) >= 3 else None

                # Resolve identifier for this row
                id_needs_visual = False
                id_visual_reasons: list[str] = []
                if is_subquestion_table and active_parent_id:
                    if col0_clean:
                        pid = parse_identifier(
                            col0_clean,
                            active_section=active_section,
                            active_parent=active_parent_id.split(".")[-1],
                        )
                        sub_lbl = pid.sub_id or col0_clean.lower().strip("(). ")
                        orig_lbl = col0_clean
                    else:
                        # Image-only identifier cell (e.g., circled i, ii)
                        sub_lbl = _ROMAN_SEQ[row_idx] if (use_roman and row_idx < len(_ROMAN_SEQ)) else chr(ord("a") + row_idx)
                        orig_lbl = f"[image:{col0_imgs[0]}]" if col0_imgs else f"[row_{row_idx + 1}]"
                        id_needs_visual = True
                        id_visual_reasons.append(
                            f"Question identifier represented as image crop ({', '.join(col0_imgs) or 'none'}); tentative label '{sub_lbl}' requires visual confirmation."
                        )
                    canonical_id = f"{active_parent_id}.{sub_lbl}"
                    unit = _build_unit_from_content(
                        canonical_id=canonical_id,
                        original_label=orig_lbl,
                        parent_id=active_parent_id,
                        section_id=active_section,
                        content_raw=content_raw,
                        content_norm=content_norm,
                        content_imgs=content_imgs,
                        identifier_imgs=col0_imgs,
                        marks=marks_val,
                        parent_marks=None,
                        row_blk=row_blk,
                        asset_by_name=asset_by_name,
                        syllabus=syllabus,
                        id_needs_visual=id_needs_visual,
                        id_visual_reasons=id_visual_reasons,
                    )
                    assessable_units.append(unit)
                    pq = parent_map[active_parent_id]
                    pq.subquestions.append(canonical_id)
                    if row_blk.page_number and row_blk.page_number not in pq.page_numbers:
                        pq.page_numbers.append(row_blk.page_number)
                    continue

                # Otherwise this row is a parent question (which may itself contain subquestions a), b)!)
                pid = parse_identifier(col0_clean, active_section=active_section)
                if pid.kind in {"parent", "compound"} and pid.canonical_id:
                    parent_canon = pid.canonical_id
                    orig_lbl = col0_clean
                elif col0_imgs:
                    # Fallback if parent ID was cropped as image
                    next_num = str(len(parent_questions) + 1)
                    parent_canon = f"{active_section}.{next_num}" if active_section else next_num
                    orig_lbl = f"[image:{col0_imgs[0]}]"
                    id_needs_visual = True
                    id_visual_reasons.append(
                        f"Parent question identifier represented as image crop ({col0_imgs[0]})."
                    )
                else:
                    warnings.append(f"Table row {row_blk.block_id} had unrecognized identifier '{col0_clean}'.")
                    continue

                # Check whether col 1 contains subquestions (via LaTeX itemize OR a)/b) lines) vs MCQ vs single question
                content_lines = [ln for ln in content_norm.split("\n") if ln.strip()]
                stem_lines, cand_parts = _extract_options_from_lines(content_lines)
                is_mcq = _looks_like_mcq(stem_lines, cand_parts, marks_val)

                # Explicit LaTeX list items inside cell (e.g., Q5 \begin{itemize}\item[a)]...\item[b)]...\end{itemize})
                explicit_subparts: list[tuple[str, str]] = []
                if content_list_items and not is_mcq:
                    for item in content_list_items:
                        lbl = clean_multiline_identifier(item.get("label") or "").strip("(). ")
                        body = item.get("text") or ""
                        if lbl:
                            # Strip leading duplicate label from flattened list item text
                            body_clean = re.sub(
                                r"^\s*\(?" + re.escape(lbl) + r"\)?[).:\]]?\s*",
                                "",
                                body,
                                flags=re.IGNORECASE,
                            ).strip()
                            explicit_subparts.append((lbl.lower(), body_clean))
                    # Stem is text before the list items
                    list_raw_texts = {item.get("text", "").strip() for item in content_list_items}
                    stem_lines = [ln for ln in content_lines if ln.strip() not in list_raw_texts]
                elif cand_parts and not is_mcq and len(cand_parts) >= 2:
                    explicit_subparts = cand_parts

                if explicit_subparts:
                    # Multipart parent question (e.g., Q5, Q6, Q7) with shared parent marks!
                    shared_ctx = "\n".join(_strip_image_tags(s) for s in stem_lines if _strip_image_tags(s)).strip()
                    stem_imgs = [im for ln in stem_lines for im in _extract_tag_names(ln)]
                    parent_unit = QuestionUnit(
                        question_id=f"q_{parent_canon}",
                        original_question_label=orig_lbl,
                        canonical_question_id=parent_canon,
                        parent_question_id=None,
                        section_id=active_section,
                        question_type="multipart",
                        question_text_raw=content_raw.strip(),
                        question_text_verified=content_norm.strip(),
                        shared_context=shared_ctx,
                        max_marks=marks_val,
                        marks_allocation_status="explicit" if marks_val is not None else "unknown",
                        is_assessable=False,
                        question_source_regions=[_build_source_region(row_blk)],
                        source_line_ids=list(row_blk.source_line_ids),
                        page_numbers=[row_blk.page_number] if row_blk.page_number else [],
                        image_assets=list(dict.fromkeys(col0_imgs + content_imgs)),
                        math_expressions=extract_math_expressions(content_raw),
                        topics=_infer_topics_for_unit(content_norm, syllabus),
                    )
                    parent_map[parent_canon] = parent_unit
                    parent_questions.append(parent_unit)

                    for sub_lbl, sub_body in explicit_subparts:
                        sub_canon = f"{parent_canon}.{sub_lbl}"
                        parent_unit.subquestions.append(sub_canon)
                        sub_imgs = list(dict.fromkeys(stem_imgs + _extract_tag_names(sub_body)))
                        # If a diagram is attached to any subpart of a shared-diagram question (e.g., Q6 transformer),
                        # associate the diagram asset with all subparts that reference it!
                        if not sub_imgs and content_imgs and any(
                            k in (shared_ctx + " " + sub_body).lower()
                            for k in ("diagram", "figure", "transformer", "this type", "above", "below")
                        ):
                            sub_imgs = list(content_imgs)

                        sub_clean = _strip_image_tags(sub_body)
                        full_for_topics = f"{shared_ctx} {sub_clean}".strip()
                        sub_unit = QuestionUnit(
                            question_id=f"q_{sub_canon}",
                            original_question_label=f"{orig_lbl}({sub_lbl})",
                            canonical_question_id=sub_canon,
                            parent_question_id=parent_canon,
                            section_id=active_section,
                            question_type=_classify_question_type(
                                full_for_topics,
                                has_options=False,
                                has_diagram=bool(sub_imgs),
                                has_subquestions=False,
                                marks=None,
                            ),
                            question_text_raw=sub_body,
                            question_text_verified=sub_clean,
                            shared_context=shared_ctx,
                            max_marks=None,  # NEVER invent individual subquestion marks!
                            parent_max_marks=marks_val,
                            marks_allocation_status="shared_parent" if marks_val is not None else "unknown",
                            is_assessable=True,
                            question_source_regions=[_build_source_region(row_blk)],
                            source_line_ids=list(row_blk.source_line_ids),
                            page_numbers=[row_blk.page_number] if row_blk.page_number else [],
                            image_assets=sub_imgs,
                            math_expressions=extract_math_expressions(sub_body),
                            topics=_infer_topics_for_unit(full_for_topics, syllabus),
                        )
                        for im_name in sub_imgs:
                            asset = asset_by_name.get(im_name)
                            if asset and asset.associated_question_id is None:
                                asset.associated_question_id = sub_canon
                        assessable_units.append(sub_unit)
                else:
                    # Single standalone assessable parent question (e.g., Q2, Q3, Q4, Q8)
                    unit = _build_unit_from_content(
                        canonical_id=parent_canon,
                        original_label=orig_lbl,
                        parent_id=None,
                        section_id=active_section,
                        content_raw=content_raw,
                        content_norm=content_norm,
                        content_imgs=content_imgs,
                        identifier_imgs=col0_imgs,
                        marks=marks_val,
                        parent_marks=None,
                        row_blk=row_blk,
                        asset_by_name=asset_by_name,
                        syllabus=syllabus,
                        id_needs_visual=id_needs_visual,
                        id_visual_reasons=id_visual_reasons,
                    )
                    parent_map[parent_canon] = unit
                    parent_questions.append(unit)
                    assessable_units.append(unit)

    return parent_questions, assessable_units, warnings


def _build_unit_from_content(
    *,
    canonical_id: str,
    original_label: str,
    parent_id: str | None,
    section_id: str | None,
    content_raw: str,
    content_norm: str,
    content_imgs: list[str],
    identifier_imgs: list[str],
    marks: float | None,
    parent_marks: float | None,
    row_blk: DocumentBlock,
    asset_by_name: dict[str, TypedImageAsset],
    syllabus: dict[str, Any] | None,
    id_needs_visual: bool,
    id_visual_reasons: list[str],
) -> QuestionUnit:
    lines = [ln for ln in content_norm.split("\n") if ln.strip()]
    stem_lines, raw_opts = _extract_options_from_lines(lines)
    is_mcq = _looks_like_mcq(stem_lines, raw_opts, marks)

    options: list[MCQOption] = []
    option_img_names: set[str] = set()
    if is_mcq:
        for opt_lbl, opt_body in raw_opts:
            opt_imgs = _extract_tag_names(opt_body)
            option_img_names.update(opt_imgs)
            opt_id = f"{canonical_id}.{opt_lbl}"
            for im_name in opt_imgs:
                asset = asset_by_name.get(im_name)
                if asset:
                    asset.asset_role = "mcq_graphical_option"
                    asset.associated_question_id = canonical_id
                    asset.associated_option_id = opt_id
            opt_clean = _strip_image_tags(opt_body)
            options.append(
                MCQOption(
                    option_id=opt_id,
                    label=opt_lbl,
                    text_raw=opt_body,
                    text_verified=opt_clean,
                    image_assets=opt_imgs,
                    is_complete=bool(opt_clean or opt_imgs),
                )
            )
        stem_clean = "\n".join(_strip_image_tags(s) for s in stem_lines if _strip_image_tags(s)).strip()
    else:
        stem_clean = "\n".join(_strip_image_tags(ln) for ln in lines if _strip_image_tags(ln)).strip()

    # Associate identifier & stem diagram assets
    for im_name in identifier_imgs:
        asset = asset_by_name.get(im_name)
        if asset:
            asset.asset_role = "question_identifier"
            asset.associated_question_id = canonical_id
    stem_diagrams: list[str] = []
    for im_name in content_imgs:
        if im_name not in option_img_names:
            stem_diagrams.append(im_name)
            asset = asset_by_name.get(im_name)
            if asset:
                if asset.asset_role == "unknown":
                    asset.asset_role = "question_diagram"
                asset.associated_question_id = canonical_id

    visual_reasons: list[str] = list(id_visual_reasons)
    if is_mcq:
        visual_reasons.extend(_detect_mcq_defects(options))

    all_unit_imgs = list(dict.fromkeys(identifier_imgs + content_imgs))
    marks_status: MarksAllocationStatus = (
        "explicit"
        if marks is not None
        else ("shared_parent" if parent_marks is not None else "unknown")
    )
    qtype = _classify_question_type(
        stem_clean,
        has_options=bool(options),
        has_diagram=bool(stem_diagrams),
        has_subquestions=False,
        marks=marks,
    )
    return QuestionUnit(
        question_id=f"q_{canonical_id}",
        original_question_label=original_label,
        canonical_question_id=canonical_id,
        parent_question_id=parent_id,
        section_id=section_id,
        question_type=qtype,
        question_text_raw=content_raw.strip(),
        question_text_verified=stem_clean,
        options=options,
        max_marks=marks,
        parent_max_marks=parent_marks,
        marks_allocation_status=marks_status,
        is_assessable=True,
        question_source_regions=[_build_source_region(row_blk)],
        source_line_ids=list(row_blk.source_line_ids),
        page_numbers=[row_blk.page_number] if row_blk.page_number else [],
        image_assets=all_unit_imgs,
        math_expressions=extract_math_expressions(content_raw),
        topics=_infer_topics_for_unit(stem_clean, syllabus),
        extraction_status="needs_visual_verification" if (id_needs_visual or visual_reasons) else "complete",
        requires_visual_verification=bool(id_needs_visual or visual_reasons),
        visual_verification_reasons=visual_reasons,
    )


def _extract_from_prose_blocks(
    doc: NormalizedDocument,
    asset_by_name: dict[str, TypedImageAsset],
    syllabus: dict[str, Any] | None,
    *,
    subject_guess: str | None = None,
) -> tuple[list[QuestionUnit], list[QuestionUnit], list[ExaminationSection], list[str]]:
    """Universal structural extractor for non-tabular (prose / list / multi-section) question papers."""
    parent_questions: list[QuestionUnit] = []
    assessable_units: list[QuestionUnit] = []
    sections: list[ExaminationSection] = []
    warnings: list[str] = []

    q_start_re = re.compile(
        r"^(?:(?:question|q\.?|ques\.?)\s*[-:.]?\s*(\d{1,3})\s*[).:\-]?\s*|(\d{1,3})\s*[).:]\s*)(.*)$",
        re.IGNORECASE,
    )
    sub_start_re = re.compile(
        r"^\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x|[a-h])\s*[).:]\s*(.*)$",
        re.IGNORECASE,
    )

    # Pass 1: Detect whether parent question numbers repeat across distinct sections
    # (only add section prefix to canonical IDs when numbering actually restarts/collides!)
    seen_q_nums_by_sec: dict[str | None, set[str]] = {}
    scan_sec: str | None = None
    for blk in doc.blocks:
        if blk.block_type in {"document_header", "continuation_header"}:
            continue
        t = blk.normalized_text.strip()
        if not t:
            continue
        if blk.block_type == "section_heading" or parse_identifier(t).kind == "section":
            meta = parse_section_header_metadata(t)
            scan_sec = meta["section_id"] or t
            seen_q_nums_by_sec.setdefault(scan_sec, set())
            continue
        qm = q_start_re.match(t)
        if qm:
            qnum = qm.group(1) or qm.group(2)
            seen_q_nums_by_sec.setdefault(scan_sec, set()).add(qnum)

    all_seen_nums: list[str] = []
    has_repeated_qnums_across_sections = False
    for sec_key, qset in seen_q_nums_by_sec.items():
        if sec_key is None:
            continue
        for qn in qset:
            if qn in all_seen_nums:
                has_repeated_qnums_across_sections = True
            else:
                all_seen_nums.append(qn)
    use_section_prefix = has_repeated_qnums_across_sections

    # Pass 2: Group blocks into sections -> raw parent groups -> child items
    active_section_obj: ExaminationSection | None = None
    parent_map: dict[str, QuestionUnit] = {}
    raw_parents: list[dict[str, Any]] = []
    active_raw_parent: dict[str, Any] | None = None
    pending_or_choice = False
    choice_group_counter = 0

    def _is_footer_code(txt: str) -> bool:
        return bool(re.match(r"^\[[A-Z0-9/\-.\s]{4,50}\]$", txt.strip()))

    for blk in doc.blocks:
        if blk.block_type in {"document_header", "continuation_header"}:
            continue
        text = blk.normalized_text.strip()
        if not text and not blk.image_refs:
            continue
        if text and _is_footer_code(text):
            continue

        # 1. Section heading ALWAYS closes preceding parent/question cleanly!
        pid = parse_identifier(text) if text else parse_identifier("")
        if blk.block_type == "section_heading" or pid.kind == "section":
            meta = blk.structural_context.get("section_meta") or parse_section_header_metadata(text)
            sec_id = str(meta.get("section_id") or pid.section_id or f"S{len(sections) + 1}")
            active_section_obj = ExaminationSection(
                section_id=sec_id,
                original_section_label=str(meta.get("original_section_label") or text),
                normalized_section_label=str(meta.get("normalized_section_label") or f"Section {sec_id}"),
                title=str(meta.get("title") or ""),
                question_type_hint=meta.get("question_type_hint") or "unknown",  # type: ignore[arg-type]
                marks_per_question=meta.get("marks_per_question"),
                declared_section_marks=meta.get("declared_section_marks"),
                required_attempt_count=meta.get("required_attempt_count"),
                page_numbers=[blk.page_number] if blk.page_number else [],
                source_regions=[_build_source_region(blk)],
            )
            sections.append(active_section_obj)
            active_raw_parent = None
            pending_or_choice = False
            continue

        # 2. Section-level instructions appearing immediately after a section heading BEFORE its first question
        if active_section_obj is not None and active_raw_parent is None:
            if _SECTION_INSTRUCTION_RE.match(text) or (
                not q_start_re.match(text) and not blk.image_refs and len(text) <= 180
            ):
                active_section_obj.instructions_raw = (
                    (active_section_obj.instructions_raw + "\n" + text).strip()
                )
                active_section_obj.instructions_verified = active_section_obj.instructions_raw
                active_section_obj.source_regions.append(_build_source_region(blk))
                if blk.page_number and blk.page_number not in active_section_obj.page_numbers:
                    active_section_obj.page_numbers.append(blk.page_number)
                instr_meta = parse_section_header_metadata(text)
                if instr_meta.get("question_type_hint") != "unknown" and active_section_obj.question_type_hint == "unknown":
                    active_section_obj.question_type_hint = instr_meta["question_type_hint"]  # type: ignore[arg-type]
                if instr_meta.get("marks_per_question") is not None and active_section_obj.marks_per_question is None:
                    active_section_obj.marks_per_question = instr_meta["marks_per_question"]
                if instr_meta.get("required_attempt_count") is not None and active_section_obj.required_attempt_count is None:
                    active_section_obj.required_attempt_count = instr_meta["required_attempt_count"]
                continue

        # 3. Standalone OR choice divider between two questions
        if _STANDALONE_OR_RE.match(text):
            pending_or_choice = True
            continue

        # 4. Inline marks at end of line like [2] or [3 marks]
        marks_val: float | None = None
        clean_text = text
        im_m = _INLINE_MARKS_RE.search(clean_text)
        if im_m:
            try:
                marks_val = float(im_m.group(1))
                clean_text = clean_text[: im_m.start()].strip()
            except ValueError:
                pass

        # 5. Start of a new parent question
        item_label = str(blk.structural_context.get("item_label_normalized") or blk.structural_context.get("item_label") or "").strip()
        q_start = q_start_re.match(clean_text) if not item_label else None
        if not q_start and item_label:
            item_pid = parse_identifier(item_label)
            if item_pid.kind == "parent" and item_pid.parent_id:
                # List item explicitly labelled as parent question (e.g., \item[Q4)])
                q_start_fake_num = item_pid.parent_id
                q_start_body = clean_text
                q_start = None
                sec_id_now = active_section_obj.section_id if active_section_obj else None
                sec_for_id = sec_id_now if use_section_prefix else None
                canon = f"{sec_for_id}.{q_start_fake_num}" if sec_for_id else q_start_fake_num
                if canon in parent_map:
                    warnings.append(f"Duplicate question number '{canon}' encountered in prose extraction.")
                    canon = f"{canon}_dup{len(raw_parents) + 1}"
                entry = {
                    "qnum": q_start_fake_num,
                    "canon": canon,
                    "section": active_section_obj,
                    "marks": marks_val,
                    "stem_blocks": [(blk, q_start_body, marks_val)],
                    "child_items": [],
                    "or_with_prev": pending_or_choice,
                }
                pending_or_choice = False
                raw_parents.append(entry)
                parent_map[canon] = None  # type: ignore[assignment]
                active_raw_parent = entry
                continue

        if q_start:
            qnum = q_start.group(1) or q_start.group(2)
            body = (q_start.group(3) or "").strip()
            sec_id_now = active_section_obj.section_id if active_section_obj else None
            sec_for_id = sec_id_now if use_section_prefix else None
            canon = f"{sec_for_id}.{qnum}" if sec_for_id else qnum
            if canon in parent_map:
                warnings.append(f"Duplicate question number '{canon}' encountered in prose extraction.")
                canon = f"{canon}_dup{len(raw_parents) + 1}"
            entry = {
                "qnum": qnum,
                "canon": canon,
                "section": active_section_obj,
                "marks": marks_val,
                "stem_blocks": [(blk, body, marks_val)],
                "child_items": [],
                "or_with_prev": pending_or_choice,
            }
            pending_or_choice = False
            raw_parents.append(entry)
            parent_map[canon] = None  # type: ignore[assignment]
            active_raw_parent = entry
            continue

        # 6. Child item under active parent (either \item[label] list_item OR prose sub_start)
        if active_raw_parent is not None:
            child_lbl: str | None = None
            child_body: str = clean_text
            if item_label:
                lbl_m = re.match(r"^\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x|[a-h])\s*[).:\]]*$", item_label, re.IGNORECASE)
                if lbl_m:
                    child_lbl = lbl_m.group(1).lower()
                    # Strip duplicated prefix if clean_text begins with the same label
                    dup_re = re.compile(rf"^\(?\s*{re.escape(lbl_m.group(1))}\s*[).:\]]\s*", re.IGNORECASE)
                    child_body = dup_re.sub("", clean_text, count=1).strip()
            if child_lbl is None:
                # Check multi-inline options on one line FIRST (e.g. "(A) 6.4%  (B) 8.0%  (C) 10.0%  (D) 5.6%")
                inline_hits = list(_INLINE_OPTION_SPLIT_RE.finditer(clean_text))
                if len(inline_hits) >= 2:
                    first_start = inline_hits[0].start()
                    if first_start > 0 and not active_raw_parent["child_items"]:
                        prefix = clean_text[:first_start].strip()
                        if prefix:
                            active_raw_parent["stem_blocks"].append((blk, prefix, None))
                    for idx_h, hm in enumerate(inline_hits):
                        olbl = (hm.group(1) or hm.group(2)).lower()
                        ostart = hm.end()
                        oend = inline_hits[idx_h + 1].start() if idx_h + 1 < len(inline_hits) else len(clean_text)
                        obody = clean_text[ostart:oend].strip()
                        active_raw_parent["child_items"].append(
                            {
                                "label": olbl,
                                "raw_label": hm.group(0).strip(),
                                "body": obody,
                                "marks": None,
                                "blocks": [blk],
                            }
                        )
                    continue

                sm = sub_start_re.match(clean_text)
                if sm:
                    child_lbl = sm.group(1).lower()
                    child_body = sm.group(2).strip()

            if child_lbl is not None:
                active_raw_parent["child_items"].append(
                    {
                        "label": child_lbl,
                        "raw_label": item_label or f"({child_lbl})",
                        "body": child_body,
                        "marks": marks_val,
                        "blocks": [blk],
                    }
                )
                continue

            # Continuation block of either the last child item or the parent stem
            if active_raw_parent["child_items"]:
                last_child = active_raw_parent["child_items"][-1]
                last_child["body"] = (last_child["body"] + "\n" + clean_text).strip() if clean_text else last_child["body"]
                last_child["blocks"].append(blk)
                if marks_val is not None and last_child["marks"] is None:
                    last_child["marks"] = marks_val
            else:
                active_raw_parent["stem_blocks"].append((blk, clean_text, marks_val))
                if marks_val is not None and active_raw_parent["marks"] is None:
                    active_raw_parent["marks"] = marks_val

    # Pass 3: Materialize parent QuestionUnits & assessable QuestionUnits with context-aware MCQ vs Subquestion classification
    for _idx_p, entry in enumerate(raw_parents):
        sec_obj: ExaminationSection | None = entry["section"]
        canon = entry["canon"]
        qnum = entry["qnum"]

        stem_blks = [b for b, _, _ in entry["stem_blocks"]]
        stem_texts = [t for _, t, _ in entry["stem_blocks"] if t]
        stem_raw = "\n".join(b.raw_text for b in stem_blks).strip()
        stem_norm = "\n".join(_strip_image_tags(t) for t in stem_texts if _strip_image_tags(t)).strip()
        stem_line_ids = list(dict.fromkeys(lid for b in stem_blks for lid in b.source_line_ids))
        stem_pages = sorted({b.page_number for b in stem_blks if b.page_number})
        stem_imgs = list(dict.fromkeys(im for b in stem_blks for im in b.image_refs))
        stem_maths = list(dict.fromkeys(me for b in stem_blks for me in b.math_expressions))
        stem_regions = [_build_source_region(b) for b in stem_blks]

        # Marks inheritance from section if parent has no explicit inline marks
        parent_marks = entry["marks"]
        parent_marks_status: MarksAllocationStatus = "explicit" if parent_marks is not None else "unknown"
        if parent_marks is None and sec_obj is not None and sec_obj.marks_per_question is not None:
            parent_marks = sec_obj.marks_per_question
            parent_marks_status = "section_inherited"

        # Handle internal OR choice group pairing with previous parent
        choice_gid: str | None = None
        is_opt = False
        if entry["or_with_prev"] and parent_questions:
            prev_p = parent_questions[-1]
            if prev_p.choice_group_id:
                choice_gid = prev_p.choice_group_id
            else:
                choice_group_counter += 1
                choice_gid = f"choice_{choice_group_counter}"
                prev_p.choice_group_id = choice_gid
                if sec_obj is not None and choice_gid not in sec_obj.choice_groups:
                    sec_obj.choice_groups.append(choice_gid)
            is_opt = True

        child_items = entry["child_items"]
        is_mcq_group = False
        if child_items:
            cand_tuples = [
                (
                    ci["label"],
                    ci["body"],
                    ci["marks"],
                    any(b.image_refs for b in ci["blocks"]),
                )
                for ci in child_items
            ]
            is_mcq_group = _is_mcq_option_group(
                stem_text=stem_norm,
                candidate_items=cand_tuples,
                section_hint=sec_obj.question_type_hint if sec_obj else "unknown",
                section_instructions=sec_obj.instructions_raw if sec_obj else "",
                parent_marks=parent_marks,
            )

        if child_items and is_mcq_group:
            # Emit ONE MCQ QuestionUnit with structured MCQOption entries!
            options: list[MCQOption] = []
            all_blks = list(stem_blks)
            for ci in child_items:
                all_blks.extend(ci["blocks"])
                opt_imgs = list(dict.fromkeys(im for b in ci["blocks"] for im in b.image_refs))
                opt_body_raw = "\n".join(b.raw_text for b in ci["blocks"]).strip()
                opt_body_clean = _strip_image_tags(ci["body"])
                options.append(
                    MCQOption(
                        option_id=f"{canon}.{ci['label']}",
                        label=ci["label"],
                        text_raw=opt_body_raw,
                        text_verified=opt_body_clean,
                        image_assets=opt_imgs,
                        is_complete=bool(opt_body_clean or opt_imgs),
                    )
                )
            all_line_ids = list(dict.fromkeys(lid for b in all_blks for lid in b.source_line_ids))
            all_pages = sorted({b.page_number for b in all_blks if b.page_number})
            all_imgs = list(dict.fromkeys(im for b in all_blks for im in b.image_refs))
            all_maths = list(dict.fromkeys(me for b in all_blks for me in b.math_expressions))
            defects = _detect_mcq_defects(options)
            unit = QuestionUnit(
                question_id=f"q_{canon}",
                original_question_label=f"Q{qnum}",
                canonical_question_id=canon,
                parent_question_id=None,
                section_id=sec_obj.section_id if sec_obj else None,
                question_type="mcq",
                selection_mode="single_choice",
                question_text_raw="\n".join(b.raw_text for b in all_blks).strip(),
                question_text_verified=stem_norm,
                options=options,
                max_marks=parent_marks,
                marks_allocation_status=parent_marks_status,
                is_optional=is_opt,
                choice_group_id=choice_gid,
                is_assessable=True,
                question_source_regions=[_build_source_region(b) for b in all_blks],
                source_line_ids=all_line_ids,
                page_numbers=all_pages,
                image_assets=all_imgs,
                math_expressions=all_maths,
                topics=_infer_topics_for_unit(stem_norm, syllabus, subject_guess=subject_guess),
                extraction_status="needs_visual_verification" if defects else "complete",
                requires_visual_verification=bool(defects),
                visual_verification_reasons=defects,
            )
            parent_questions.append(unit)
            assessable_units.append(unit)
            if sec_obj is not None:
                sec_obj.question_ids.append(canon)
            continue

        if child_items and not is_mcq_group:
            # Multipart parent container + assessable subquestions!
            parent_unit = QuestionUnit(
                question_id=f"q_{canon}",
                original_question_label=f"Q{qnum}",
                canonical_question_id=canon,
                parent_question_id=None,
                section_id=sec_obj.section_id if sec_obj else None,
                question_type="multipart",
                question_text_raw=stem_raw,
                question_text_verified=stem_norm,
                shared_context=stem_norm,
                max_marks=parent_marks,
                marks_allocation_status=parent_marks_status,
                is_optional=is_opt,
                choice_group_id=choice_gid,
                subquestions=[],
                is_assessable=False,
                question_source_regions=stem_regions,
                source_line_ids=stem_line_ids,
                page_numbers=stem_pages,
                image_assets=stem_imgs,
                math_expressions=stem_maths,
                topics=_infer_topics_for_unit(stem_norm, syllabus, subject_guess=subject_guess),
            )
            for ci in child_items:
                sub_lbl = ci["label"]
                sub_canon = f"{canon}.{sub_lbl}"
                parent_unit.subquestions.append(sub_canon)
                c_blks = ci["blocks"]
                c_raw = "\n".join(b.raw_text for b in c_blks).strip()
                c_clean = _strip_image_tags(ci["body"])
                c_imgs = list(dict.fromkeys(im for b in c_blks for im in b.image_refs))
                c_maths = list(dict.fromkeys(me for b in c_blks for me in b.math_expressions))
                c_marks = ci["marks"]
                c_marks_status: MarksAllocationStatus = (
                    "explicit"
                    if c_marks is not None
                    else ("shared_parent" if parent_marks is not None else "unknown")
                )
                c_qtype = _classify_question_type(
                    f"{stem_norm} {c_clean}",
                    has_options=False,
                    has_diagram=bool(c_imgs or stem_imgs),
                    has_subquestions=False,
                    marks=c_marks or parent_marks,
                )
                sub_unit = QuestionUnit(
                    question_id=f"q_{sub_canon}",
                    original_question_label=f"Q{qnum}({sub_lbl})",
                    canonical_question_id=sub_canon,
                    parent_question_id=canon,
                    section_id=sec_obj.section_id if sec_obj else None,
                    question_type=c_qtype,
                    question_text_raw=c_raw,
                    question_text_verified=c_clean,
                    shared_context=stem_norm,
                    max_marks=c_marks,
                    parent_max_marks=parent_marks if c_marks is None else None,
                    marks_allocation_status=c_marks_status,
                    is_optional=is_opt,
                    choice_group_id=choice_gid,
                    is_assessable=True,
                    question_source_regions=[_build_source_region(b) for b in c_blks],
                    source_line_ids=list(dict.fromkeys(lid for b in c_blks for lid in b.source_line_ids)),
                    page_numbers=sorted({b.page_number for b in c_blks if b.page_number} or set(stem_pages)),
                    image_assets=list(dict.fromkeys(stem_imgs + c_imgs)),
                    math_expressions=list(dict.fromkeys(stem_maths + c_maths)),
                    topics=_infer_topics_for_unit(f"{stem_norm} {c_clean}", syllabus, subject_guess=subject_guess),
                )
                assessable_units.append(sub_unit)
            parent_questions.append(parent_unit)
            if sec_obj is not None:
                sec_obj.question_ids.append(canon)
            continue

        # Standalone non-multipart question (may still have diagram, proof, numerical, or inline MCQ)
        qtype = _classify_question_type(
            stem_norm,
            has_options=False,
            has_diagram=bool(stem_imgs),
            has_subquestions=False,
            marks=parent_marks,
        )
        unit = QuestionUnit(
            question_id=f"q_{canon}",
            original_question_label=f"Q{qnum}",
            canonical_question_id=canon,
            parent_question_id=None,
            section_id=sec_obj.section_id if sec_obj else None,
            question_type=qtype,
            question_text_raw=stem_raw,
            question_text_verified=stem_norm,
            max_marks=parent_marks,
            marks_allocation_status=parent_marks_status,
            is_optional=is_opt,
            choice_group_id=choice_gid,
            is_assessable=True,
            question_source_regions=stem_regions,
            source_line_ids=stem_line_ids,
            page_numbers=stem_pages,
            image_assets=stem_imgs,
            math_expressions=stem_maths,
            topics=_infer_topics_for_unit(stem_norm, syllabus, subject_guess=subject_guess),
        )
        parent_questions.append(unit)
        assessable_units.append(unit)
        if sec_obj is not None:
            sec_obj.question_ids.append(canon)

    return parent_questions, assessable_units, sections, warnings


def apply_question_visual_verification(
    inventory: QuestionInventoryV4,
    *,
    verifier: VisualVerifier | None,
    page_renders: dict[int, Path] | None = None,
    images_by_name: dict[str, Path] | None = None,
    target_question_ids: set[str] | None = None,
) -> list[str]:
    """Run targeted multimodal verification for question units flagged with visual defects."""
    notes: list[str] = []
    if verifier is None or not verifier.enabled or not page_renders:
        return notes

    by_page: dict[int, list[QuestionUnit]] = {}
    for unit in inventory.assessable_units:
        if target_question_ids is not None and unit.canonical_question_id not in target_question_ids:
            continue
        if not unit.requires_visual_verification:
            continue
        page_num = unit.page_numbers[0] if unit.page_numbers else 1
        by_page.setdefault(page_num, []).append(unit)

    unit_by_id = {u.canonical_question_id: u for u in inventory.assessable_units}
    for page_num, units in sorted(by_page.items()):
        page_img = page_renders.get(page_num)
        if page_img is None or not page_img.is_file():
            notes.append(f"Question page {page_num} render unavailable for visual verification.")
            continue

        items_payload = [
            {
                "canonical_question_id": u.canonical_question_id,
                "original_question_label": u.original_question_label,
                "question_type": u.question_type,
                "question_text_ocr": u.question_text_verified,
                "options_ocr": [
                    {"label": o.label, "text": o.text_verified or o.text_raw, "has_image": bool(o.image_assets)}
                    for o in u.options
                ],
                "max_marks_ocr": u.max_marks,
                "verification_reasons": u.visual_verification_reasons,
            }
            for u in units
        ]
        crop_paths: list[Path] = []
        if images_by_name:
            for u in units:
                for ref in u.image_assets:
                    if ref in images_by_name and images_by_name[ref] not in crop_paths:
                        crop_paths.append(images_by_name[ref])

        result, err = verifier.verify_question_page_items(
            page_number=page_num,
            page_image_path=page_img,
            items_needing_verification=items_payload,
            extra_crop_paths=crop_paths[:3],
        )
        if err or not result:
            notes.append(f"Question visual verification on page {page_num} skipped/failed: {err}")
            continue

        for item in result.get("verified_items") or []:
            qid = str(item.get("canonical_question_id") or "").strip()
            unit = unit_by_id.get(qid)
            if unit is None:
                continue
            v_label = str(item.get("verified_label") or "").strip()
            if v_label:
                unit.original_question_label = v_label
            v_text = str(item.get("question_text_verified") or "").strip()
            if v_text:
                unit.question_text_verified = v_text

            v_opts = item.get("options") or []
            if v_opts and unit.question_type == "mcq":
                existing_by_lbl = {o.label.lower(): o for o in unit.options}
                rebuilt: list[MCQOption] = []
                for opt in v_opts:
                    lbl = str(opt.get("label") or "").strip().lower().strip("(). ")
                    if not lbl:
                        continue
                    prev = existing_by_lbl.get(lbl)
                    v_opt_text = str(opt.get("text_verified") or opt.get("text") or "").strip()
                    rebuilt.append(
                        MCQOption(
                            option_id=f"{unit.canonical_question_id}.{lbl}",
                            label=lbl,
                            text_raw=prev.text_raw if prev else "",
                            text_verified=v_opt_text or (prev.text_verified if prev else ""),
                            image_assets=list(prev.image_assets) if prev else [],
                            is_complete=bool(v_opt_text or (prev and prev.image_assets) or opt.get("is_graphical")),
                            visually_verified=True,
                        )
                    )
                if rebuilt:
                    rebuilt.sort(key=lambda o: o.label)
                    unit.options = rebuilt

            v_uncert = [str(x).strip() for x in (item.get("uncertainty_reasons") or []) if str(x).strip()]
            unit.uncertainty_reasons = list(dict.fromkeys(unit.uncertainty_reasons + v_uncert))
            unit.visual_verification_used = True
            # Re-check MCQ defects & math fidelity after visual repair
            remaining = _detect_mcq_defects(unit.options) if unit.question_type == "mcq" else []
            is_chem = (inventory.subject_guess or "").strip().lower() == "chemistry"
            remaining.extend(_detect_question_fidelity_warnings(unit.question_text_verified, is_chemistry=is_chem))
            unit.visual_verification_reasons = remaining
            unit.requires_visual_verification = bool(remaining)
            unit.extraction_status = "visually_verified" if not remaining else "needs_visual_verification"
            unit.evidence_characteristics = _build_evidence_characteristics(unit, is_chemistry=is_chem)
            notes.append(f"Visually verified Q{qid} from question page {page_num}.")

    inventory.seal()
    return notes


def extract_question_inventory(
    doc: NormalizedDocument,
    *,
    syllabus: dict[str, Any] | None = None,
    subject_hint: str | None = None,
    verifier: VisualVerifier | None = None,
    page_renders: dict[int, Path] | None = None,
    images_by_name: dict[str, Path] | None = None,
    version: int = 1,
) -> QuestionInventoryV4:
    """Stage A1 entry point: build an independent, sealed QuestionInventoryV4."""
    asset_by_name = {
        Path(a.storage_reference).name: a for a in doc.image_assets
    }
    for a in doc.image_assets:
        cname = Path(a.storage_reference).name
        asset_by_name[cname] = a

    resolved_subject = doc.metadata.get("subject_guess") or subject_hint
    is_chem = (resolved_subject or "").strip().lower() == "chemistry"
    sections: list[ExaminationSection] = []

    has_table_rows = any(b.block_type == "table_row" for b in doc.blocks)
    if has_table_rows:
        parent_questions, assessable_units, warnings = _extract_from_tabular_rows(
            doc, asset_by_name, syllabus
        )
    else:
        parent_questions, assessable_units, sections, warnings = _extract_from_prose_blocks(
            doc, asset_by_name, syllabus, subject_guess=resolved_subject
        )

    # Fallback: if tabular extraction returned empty, try prose
    if not assessable_units and has_table_rows:
        parent_questions, assessable_units, sections, prose_warnings = _extract_from_prose_blocks(
            doc, asset_by_name, syllabus, subject_guess=resolved_subject
        )
        warnings.extend(prose_warnings)

    # Populate decoupled EvidenceCharacteristics & flag suspected OCR corruption on every unit
    for u in assessable_units:
        ec = _build_evidence_characteristics(u, is_chemistry=is_chem)
        u.evidence_characteristics = ec
        if ec.get("fidelity_warnings"):
            u.requires_visual_verification = True
            u.extraction_status = "needs_visual_verification"
            for fw in ec["fidelity_warnings"]:
                if fw not in u.visual_verification_reasons:
                    u.visual_verification_reasons.append(fw)
    for pq in parent_questions:
        if pq.evidence_characteristics is None:
            pq.evidence_characteristics = _build_evidence_characteristics(pq, is_chemistry=is_chem)

    computed_marks = _reconcile_parent_marks(parent_questions, assessable_units, sections or None)
    declared_marks = doc.metadata.get("declared_max_marks")
    if (
        declared_marks is not None
        and computed_marks is not None
        and abs(float(declared_marks) - float(computed_marks)) > 0.01
    ):
        warnings.append(
            f"Declared max marks ({declared_marks}) differs from computed parent marks ({computed_marks})."
        )

    inventory = QuestionInventoryV4(
        version=version,
        document_id=doc.document_id,
        exam_title=doc.metadata.get("exam_title"),
        subject_guess=resolved_subject,
        class_level=doc.metadata.get("class_level"),
        declared_max_marks=declared_marks,
        computed_max_marks=computed_marks,
        sections=[s.model_dump() for s in sections],
        parent_questions=parent_questions,
        assessable_units=assessable_units,
        image_assets=list(doc.image_assets),
        extraction_warnings=warnings,
    )

    # Apply targeted visual verification for flagged defects (missing MCQ options, image IDs, corrupted math OCR)
    vis_notes = apply_question_visual_verification(
        inventory,
        verifier=verifier,
        page_renders=page_renders,
        images_by_name=images_by_name,
    )
    if vis_notes:
        inventory.extraction_warnings.extend(vis_notes)

    return inventory.seal()
