"""Structured Mathematical Working & Explicit MCQ Student Response Extractors (AcadLift V4.2).

Strictly evidence-preserving:
  - Extracts given quantities, set enumerations, stated formulas, substitutions,
    multi-line calculation steps, final answer candidates, and crossed-out working.
  - NEVER corrects a student's mathematical mistakes (e.g., preserves {4, 9, 16, 25}
    or 4/25 faithfully).
  - Extracts MCQ selections independently, explicitly detecting label-vs-value
    conflicts and flagging visual verification instead of guessing.
"""

from __future__ import annotations

import re

from app.analysis.schemas_v4 import AnswerBlock, QuestionInventoryV4, QuestionUnit
from app.analysis.schemas_v4_2 import (
    FinalAnswerCandidate,
    MathematicalWorkingRecord,
    MathematicalWorkingStep,
    MCQStudentResponseRecord,
)

_SET_ENUM_RE = re.compile(r"([A-Za-z'\s]{1,20}\s*=\s*\{[^}]{1,200}\}|\{[^}]{2,200}\})")
_GIVEN_QTY_RE = re.compile(
    r"^\s*(?:given\s*:?\s*)?(?:investment|rate\s+of\s+dividend|dividend|nominal\s+value|market\s+value|"
    r"n\.?v\.?|m\.?v\.?|total\s+(?:number\s+of\s+\w+|cards|letters)?|sample\s+space|mass|temp(?:erature)?|"
    r"radius|angle|side|principal|time|speed|distance)\s*[=:]\s*.+$",
    re.IGNORECASE,
)
_FORMULA_RE = re.compile(
    r"(?:=\s*(?:\\frac\{[^}]+\}\{[^}]+\}|[A-Za-z\s]{3,25}/[A-Za-z\s]{2,20})|\bP\s*\([^)]{2,60}\)\s*=|\b(?:formula|annual\s+income|return\s*%|probability)\s*[=:])",
    re.IGNORECASE,
)
_FINAL_ANS_RE = re.compile(
    r"(?:(?:=>|⇒|\\Rightarrow)\s*([^;\n]+)|=\s*([^=\n]+?)\s*(?:\(ans\.?\)|\bans\.?\b|$))",
    re.IGNORECASE,
)
_MCQ_LABEL_VALUE_RE = re.compile(
    r"^\s*(?:\(\s*([a-e])\s*\)|([a-e])\s*[).:])\s*(.*)$",
    re.IGNORECASE,
)
_STANDALONE_LETTER_RE = re.compile(r"^\s*(?:option\s+|ans(?:wer)?\s*[:=-]?\s*)?\(?\s*([a-e])\s*\)?\s*\.?\s*$", re.IGNORECASE)


def _normalize_option_value(text: str) -> str:
    s = (text or "").strip().lower()
    s = s.replace("₹", "rs").replace("rs.", "rs").replace(",", "").replace(" ", "")
    s = s.replace("\\circ", "°").replace("^{\\circ}", "°").replace("^\\circ", "°").replace("deg", "°")
    s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1/\2", s)
    s = re.sub(r"[^a-z0-9./%°\-]", "", s)
    return s


def extract_mathematical_working_for_block(
    ans: AnswerBlock,
    *,
    question_id_candidate: str | None = None,
) -> MathematicalWorkingRecord:
    """Extract structured mathematical working from one AnswerBlock without altering student mistakes."""
    active_text = (ans.answer_text_final or ans.visual_transcription or ans.answer_text_normalized or "").strip()
    ocr_text = (ans.answer_text_normalized or ans.answer_text_raw or "").strip()
    lines = [ln.strip() for ln in active_text.splitlines() if ln.strip()]

    given: list[str] = []
    sets_found: list[str] = []
    formulas: list[str] = []
    substitutions: list[str] = []
    steps: list[MathematicalWorkingStep] = []
    final_cands: list[FinalAnswerCandidate] = []
    fidelity_notes: list[str] = []

    page_num = ans.answer_page_numbers[0] if ans.answer_page_numbers else None

    for idx, line in enumerate(lines, start=1):
        step_type = "calculation"
        if _GIVEN_QTY_RE.match(line):
            given.append(line)
            step_type = "given_quantity"
        for sm in _SET_ENUM_RE.finditer(line):
            s_val = sm.group(1).strip()
            if s_val not in sets_found:
                sets_found.append(s_val)
            if step_type == "calculation":
                step_type = "set_enumeration"
        if _FORMULA_RE.search(line) and not re.search(r"=\s*\d", line):
            formulas.append(line)
            step_type = "formula"
        elif "=" in line and re.search(r"\d", line):
            if re.search(r"[×x*/]|\\frac", line):
                substitutions.append(line)
                step_type = "substitution"

        steps.append(
            MathematicalWorkingStep(
                step_index=idx,
                step_type=step_type,  # type: ignore[arg-type]
                raw_expression=line,
                normalized_expression=re.sub(r"\s+", " ", line).strip(),
                is_crossed_out=False,
                page_number=page_num,
            )
        )

    # Record crossed-out working separately
    for co in ans.crossed_out_content:
        if co.strip():
            steps.append(
                MathematicalWorkingStep(
                    step_index=len(steps) + 1,
                    step_type="crossed_out",
                    raw_expression=co.strip(),
                    normalized_expression=co.strip(),
                    is_crossed_out=True,
                    page_number=page_num,
                    note="Struck through by student.",
                )
            )

    # Extract final answer candidate from last few lines with = or => or (Ans)
    for step_idx in range(len(lines) - 1, -1, -1):
        ln = lines[step_idx]
        m = _FINAL_ANS_RE.search(ln)
        if m:
            val = (m.group(1) or m.group(2) or "").strip(" .;")
            if val and len(val) <= 80:
                ocr_conflict = bool(
                    ans.visual_transcription
                    and ocr_text
                    and _normalize_option_value(val)
                    and _normalize_option_value(val) not in _normalize_option_value(ocr_text)
                )
                final_cands.append(
                    FinalAnswerCandidate(
                        value_raw=val,
                        value_normalized=_normalize_option_value(val),
                        source_step_index=step_idx + 1,
                        confidence="high" if ans.visual_verification_used else "medium",
                        conflicts_with_ocr=ocr_conflict,
                        note="Visual transcription differs from raw OCR fraction/digit." if ocr_conflict else "",
                    )
                )
                if ocr_conflict:
                    fidelity_notes.append(
                        f"Final value '{val}' from visual transcription differs from raw OCR text."
                    )
                break

    anomalies = [
        f"{an.get('anomaly_type', 'anomaly')}: {an.get('raw_excerpt', '')}"
        for an in (ans.ocr_anomalies or [])
        if an.get("resolution_status", "unresolved") != "visually_resolved"
    ]
    if "<smiles>" in active_text.lower() and not any("smiles" in a.lower() for a in anomalies):
        anomalies.append("Unresolved <smiles> markup present in active answer text.")

    return MathematicalWorkingRecord(
        answer_id=ans.answer_id,
        question_id_candidate=question_id_candidate or ans.normalized_question_label or None,
        given_quantities=given,
        sets_or_enumerations=sets_found,
        formulas_stated=formulas,
        substitutions=substitutions,
        calculation_steps=steps,
        final_answer_candidates=final_cands,
        crossed_out_working=list(ans.crossed_out_content),
        unresolved_anomalies=anomalies,
        fidelity_notes=fidelity_notes,
    )


def extract_all_mathematical_working(
    answers: list[AnswerBlock],
    *,
    qid_by_answer_id: dict[str, str] | None = None,
) -> list[MathematicalWorkingRecord]:
    qid_map = qid_by_answer_id or {}
    out: list[MathematicalWorkingRecord] = []
    for ans in answers:
        if ans.content_type in {"mathematical_working", "mixed", "text", "unknown"}:
            txt = ans.answer_text_final or ans.visual_transcription or ans.answer_text_normalized
            if re.search(r"(?:[=÷×₹%]|\d+\s*/\s*\d+|\\frac|\{[^}]+\}|probability|shares|dividend|angle|triangle)", txt, re.IGNORECASE) or ans.math_expressions or ans.ocr_anomalies:
                out.append(
                    extract_mathematical_working_for_block(
                        ans,
                        question_id_candidate=qid_map.get(ans.answer_id),
                    )
                )
    return out


def extract_mcq_student_response_for_block(
    ans: AnswerBlock,
    *,
    question_unit: QuestionUnit | None = None,
) -> MCQStudentResponseRecord:
    """Explicitly extract a student's MCQ selection and flag any label-vs-value conflicts."""
    qid = question_unit.canonical_question_id if question_unit else (ans.normalized_question_label or None)
    text = (ans.answer_text_final or ans.visual_transcription or ans.answer_text_normalized or "").strip()

    if ans.answer_state == "crossed_out" and not text:
        return MCQStudentResponseRecord(
            answer_id=ans.answer_id,
            question_id_candidate=qid,
            selection_evidence_type="crossed_out_only",
            selection_status="missing",
            source_regions=list(ans.source_regions),
        )

    # Take the primary non-empty answer line (ignoring trailing rough work lines like "100x = ...")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    primary_line = lines[0] if lines else ""
    # Strip leading "Question N" if still present
    primary_line = re.sub(r"^(?:question|q\.?|ques\.?|qrestion)\s*[-:.]?\s*\d+\s*[).:\-]?\s*", "", primary_line, flags=re.IGNORECASE).strip()

    selected_lbl: str | None = None
    norm_opt: str | None = None
    written_val = ""
    evidence_type = "missing"

    m_lv = _MCQ_LABEL_VALUE_RE.match(primary_line)
    if m_lv:
        raw_ch = (m_lv.group(1) or m_lv.group(2) or "").strip()
        selected_lbl = raw_ch.upper()
        norm_opt = raw_ch.lower()
        written_val = (m_lv.group(3) or "").strip()
        evidence_type = "written_label_and_value" if written_val else "written_label_only"
    else:
        m_let = _STANDALONE_LETTER_RE.match(primary_line)
        if m_let:
            raw_ch = m_let.group(1).strip()
            selected_lbl = raw_ch.upper()
            norm_opt = raw_ch.lower()
            evidence_type = "written_label_only"
        else:
            # Handle OCR drop of parenthesis like "C = 1000" or "B 8.0%"
            m_loose = re.match(r"^([A-E])\s*[=:\-]\s*(.+)$", primary_line)
            if m_loose:
                selected_lbl = m_loose.group(1).upper()
                norm_opt = m_loose.group(1).lower()
                written_val = m_loose.group(2).strip()
                evidence_type = "written_label_and_value"
            elif primary_line:
                written_val = primary_line
                evidence_type = "written_value_only"

    # Cross-check against question options (strictly for conflict detection — NEVER auto-correcting!)
    conflict = False
    conflict_detail = ""
    requires_vis = False
    if question_unit and question_unit.options:
        opt_by_lbl = {o.label.lower(): (o.text_verified or o.text_raw) for o in question_unit.options}
        if norm_opt and norm_opt not in opt_by_lbl:
            conflict = True
            conflict_detail = f"Selected label '{norm_opt}' is not among question options {sorted(opt_by_lbl.keys())}."
            requires_vis = True
        elif norm_opt and written_val:
            expected_opt_norm = _normalize_option_value(opt_by_lbl[norm_opt])
            written_norm = _normalize_option_value(written_val)
            # Check if written value disagrees with the selected option's text
            is_short_numeric = bool(re.match(r"^(?:rs)?-?\d+(?:[./]\d+)?[%°]?$", expected_opt_norm))
            values_match = (
                written_norm == expected_opt_norm
                if is_short_numeric
                else (written_norm == expected_opt_norm or expected_opt_norm in written_norm or written_norm in expected_opt_norm)
            )
            if expected_opt_norm and written_norm and not values_match:
                matching_other = [
                    lbl for lbl, otxt in opt_by_lbl.items()
                    if lbl != norm_opt and _normalize_option_value(otxt) == written_norm
                ]
                conflict = True
                if matching_other:
                    conflict_detail = (
                        f"Student wrote label '({selected_lbl})' with value '{written_val}', "
                        f"which matches option ({matching_other[0].upper()}) instead of ({selected_lbl})='{opt_by_lbl[norm_opt]}'."
                    )
                else:
                    conflict_detail = (
                        f"Student wrote label '({selected_lbl})' with value '{written_val}', "
                        f"which differs from option ({selected_lbl}) text '{opt_by_lbl[norm_opt]}' (possible OCR distortion)."
                    )
                requires_vis = not ans.visual_verification_used
        elif not norm_opt and written_val:
            written_norm = _normalize_option_value(written_val)
            matches = [
                lbl for lbl, otxt in opt_by_lbl.items()
                if _normalize_option_value(otxt) and _normalize_option_value(otxt) == written_norm
            ]
            if len(matches) == 1:
                norm_opt = matches[0]
                selected_lbl = matches[0].upper()

    if conflict:
        status = "conflict_review_required"
    elif norm_opt:
        status = "explicit_verified" if ans.visual_verification_used else "explicit_unverified"
    elif ans.image_assets:
        evidence_type = "graphical_selection"
        status = "ambiguous"
        requires_vis = not ans.visual_verification_used
    else:
        status = "missing"

    return MCQStudentResponseRecord(
        answer_id=ans.answer_id,
        question_id_candidate=qid,
        selected_option_label=selected_lbl,
        normalized_option_id=norm_opt,
        written_answer_raw=written_val,
        written_answer_normalized=_normalize_option_value(written_val),
        selection_evidence_type=evidence_type,  # type: ignore[arg-type]
        label_value_conflict=conflict,
        conflict_detail=conflict_detail,
        selection_status=status,  # type: ignore[arg-type]
        requires_visual_verification=requires_vis,
        source_regions=list(ans.source_regions),
    )


def extract_all_mcq_student_responses(
    answers: list[AnswerBlock],
    *,
    question_inventory: QuestionInventoryV4 | None = None,
    qid_by_answer_id: dict[str, str] | None = None,
) -> list[MCQStudentResponseRecord]:
    unit_by_id = {u.canonical_question_id: u for u in (question_inventory.assessable_units if question_inventory else [])}
    qid_map = qid_by_answer_id or {}
    out: list[MCQStudentResponseRecord] = []
    for ans in answers:
        qid = qid_map.get(ans.answer_id) or ans.normalized_question_label
        unit = unit_by_id.get(qid)
        is_mcq_unit = unit is not None and unit.question_type == "mcq"
        if is_mcq_unit or ans.content_type == "mcq_choice":
            out.append(extract_mcq_student_response_for_block(ans, question_unit=unit))
    return out
