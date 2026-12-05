"""Stage A2: Independent student answer inventory extraction.

Extracts all handwritten student answer blocks independently from the question
inventory. Focuses strictly on segmentation, numbering normalization, evidence
preservation, crossed-out/correction tracking, teacher-annotation separation,
and targeted multimodal visual transcription — never grading or semantic matching.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.analysis.mmd_parser import (
    extract_math_expressions,
    is_continuation_cover_sheet_line,
    parse_identifier,
)
from app.analysis.schemas_v4 import (
    AnswerBlock,
    AnswerContentType,
    AnswerCorrection,
    AnswerInventoryV4,
    ConfidenceIndicator,
    DocumentBlock,
    NonAnswerBlock,
    NormalizedDocument,
    SourceRegionV4,
    TeacherAnnotation,
    TypedImageAsset,
)
from app.analysis.schemas_v4_2 import (
    IdentifierCandidate,
    IdentifierCandidateRecord,
    OCRModalityAnomaly,
)
from app.analysis.visual_verifier import VisualVerifier

_IMAGE_TAG_RE = re.compile(r"\[\[IMAGE:([^\]]+)\]\]")

# Detect an explicit parent heading standalone on a line: "Question - 1", "Q6)", "Q7)", "Question 2"
_STANDALONE_PARENT_RE = re.compile(
    r"^\s*(?:q[ru]est[il1]?on|question|q\.?|ques\.?|ans(?:wer)?\.?)\s*[-:.\"'`]*\s*(\d{1,3})\s*[).:\]]*\s*$",
    re.IGNORECASE,
)

# Detect inline compound start: "1) i) ...", "Q6(a) ...", "5.a) ..."
_START_COMPOUND_RE = re.compile(
    r"^\s*(?:(?:q[ru]est[il1]?on|question|q\.?|ques\.?|ans(?:wer)?\.?)\s*[-:.]?\s*)?(\d{1,3})\s*[).:\-]\s*"
    r"\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x|[a-h])\s*[).:\]]\s*(.*)$",
    re.IGNORECASE,
)

# Detect inline parent start: "Q3) Soft iron...", "Question 9 (B) 110°", "Qrestion \" \\(7 \\quad\\) C \\(=1000\\)"
_START_PARENT_RE = re.compile(
    r"^\s*(?:q[ru]est[il1]?on|question|q\.?|ques\.?|ans(?:wer)?\.?)\s*[-:.\"'`]*\s*(?:\\\(\s*|\$\s*)?(\d{1,3})(?:\s*\\quad|\s*\\\)|\s*\$)?(?:\s*[).:\]]\s*|\s+)(.+)$",
    re.IGNORECASE,
)

# Bare numbered start at line start: "2) ...", "3. ..."
_START_BARE_NUM_RE = re.compile(r"^\s*(\d{1,3})\s*[).:]\s+(.+)$")

# Subquestion start at line start: "i) ...", "iii) ...", "(a) ...", "b) ...", "(b) ..."
_START_SUB_ROMAN_RE = re.compile(
    r"^\s*\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x)\s*[).:\]]\s*(.*)$",
    re.IGNORECASE,
)
_START_SUB_OCR_III_RE = re.compile(
    r"^\s*\(?\s*(?:in|iii|111|m|iii)\s*[).:\]]\s+(.+)$",
    re.IGNORECASE,
)
_START_SUB_OCR_II_NOISE_RE = re.compile(
    r"^\s*\(?\s*(?:u|n|11)\s*[).:\]]\s*\"?(.+)$",
    re.IGNORECASE,
)
_START_SUB_ALPHA_RE = re.compile(
    r"^\s*(?:\(([a-h])\)|([a-h])\))\s*(.*)$",
    re.IGNORECASE,
)
_CONTINUATION_THEREFORE_CUE_RE = re.compile(
    r"^(?:the\s+probability|hence|therefore|so,?\s|now,?\s|total\s*=|thus\b)",
    re.IGNORECASE,
)
_MCQ_VALUE_BODY_RE = re.compile(
    r"^(?:₹|rs\.?)?\s*-?\d+(?:[.,/]\d+)?\s*(?:%|°|\\circ|cm|m|g|kg|j|kj|v|a)?\.?$",
    re.IGNORECASE,
)
_SMILES_TAG_RE = re.compile(r"<\s*smiles\s*>.*?</\s*smiles\s*>", re.IGNORECASE | re.DOTALL)

# Inline subquestion split embedded mid-line (e.g. Mathpix merges "direction of b)Len2's law..."
# or "direction of b) Len2's law..."). Note full-width '）' often has no trailing space after normalization.
_INLINE_SUB_SPLIT_RE = re.compile(
    r"(?<=\s)(?=(?:\([a-h]\)|[a-h]\)|(?:viii|vii|vi|iv|ix|iii|ii)\))\s*[A-Z])",
)

# Trailing garbled sub-marker cluster before a diagram row (e.g. "(a) (i) (a)" at end of a line)
_TRAILING_GARBLED_SUB_RE = re.compile(
    r"\s+(\([a-d]\)\s+\([ivx]+\)\s+\([a-d]\)|\(\s*[ivx]+\s*\)\s*\([a-d]\))\s*$",
    re.IGNORECASE,
)

# Words indicating an abrupt/incomplete fragment when appearing at the very end of a short line
_ABRUPT_END_WORDS = {
    "on", "of", "the", "a", "an", "in", "to", "for", "with", "by", "as", "is", "are", "was", "were", "that", "which", "and", "or", "but",
}

# Patterns indicating likely OCR corruption / dropped critical predicate
_GARBLED_OCR_PATTERNS = (
    re.compile(r"\bis\s+as\s+the\b", re.IGNORECASE),  # missing predicate after "is" (e.g. "S_1 is [open] as the")
    re.compile(r"[A-Za-z]/[A-Za-z]"),  # OCR slash inside word like "trams/ormer"
    re.compile(r"[A-Za-z]\d[A-Za-z]"),  # digit inside word like "Len2's"
    re.compile(r"\?\s*$"),  # trailing OCR uncertainty '?'
)

_ROMAN_LIST = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _IMAGE_TAG_RE.sub("", text or "")).strip()


def _extract_tags(text: str) -> list[str]:
    return list(dict.fromkeys(_IMAGE_TAG_RE.findall(text or "")))


def _redact_pii_line(text: str) -> str:
    """Mask likely student-identifying lines in non-answer metadata summaries."""
    low = text.lower()
    if any(k in low for k in ("name", "roll", "maity", "signature", "invigilator", "sec")):
        return "[REDACTED_HEADER_METADATA]"
    return text[:120]


def _is_right_margin_annotation(
    asset: TypedImageAsset | None,
    page_dims: dict[int, float],
) -> bool:
    """Detect small/medium right-margin crops that are typically teacher ticks/marks."""
    if asset is None or asset.bounding_box is None or asset.page_number is None:
        return False
    pw = page_dims.get(asset.page_number)
    if not pw or pw <= 0:
        return False
    x_ratio = asset.bounding_box.top_left_x / pw
    w_ratio = asset.bounding_box.width / pw
    return x_ratio >= 0.65 and w_ratio <= 0.30


def _segment_single_text(
    text: str,
    *,
    next_block_is_diagram: bool,
) -> list[str]:
    """Split a normalized MMD block if Mathpix merged multiple answer parts or embedded parent headings."""
    working = text.strip()
    if not working:
        return []

    # 0. Split multi-line list items when an embedded line starts a new Question/Section heading
    if "\n" in working:
        raw_lines = working.splitlines()
        chunks: list[list[str]] = [[]]
        for ln in raw_lines:
            ln_clean = _strip_tags(ln)
            if chunks[-1] and (
                _STANDALONE_PARENT_RE.match(ln_clean)
                or _START_PARENT_RE.match(ln_clean)
                or parse_identifier(ln_clean).kind == "section"
            ):
                chunks.append([ln])
            else:
                chunks[-1].append(ln)
        if len(chunks) > 1:
            out_segs: list[str] = []
            for ch in chunks:
                joined = "\n".join(ch).strip()
                if joined:
                    out_segs.extend(_segment_single_text(joined, next_block_is_diagram=False))
            return out_segs

    segments: list[str] = []
    # 1. Check trailing garbled sub-marker cluster right before a diagram block
    #    e.g., "1) i) in the vertically downward direction (a) (i) (a)" + diagram
    if next_block_is_diagram:
        tail_m = _TRAILING_GARBLED_SUB_RE.search(working)
        if tail_m and tail_m.start() > 5:
            head = working[: tail_m.start()].strip()
            tail = tail_m.group(1).strip()
            if head:
                segments.append(head)
            if tail:
                segments.append(tail)
            return segments

    # 2. Split inline subquestion boundary like "... direction of b) Len2's law..."
    #    Be careful not to split MCQ answer choices like "iii) (d) both 'b' and (c)"!
    if not re.match(r"^\s*(?:viii|vii|vi|iv|ix|iii|ii|i)\)\s*\([a-d]\)", working, re.IGNORECASE):
        pieces = _INLINE_SUB_SPLIT_RE.split(working)
        if len(pieces) > 1:
            # Verify each subsequent piece actually starts with a sublabel followed by prose (not just "(c)")
            merged: list[str] = [pieces[0].strip()]
            for piece in pieces[1:]:
                p = piece.strip()
                if len(p) >= 12 and re.match(r"^(?:\([a-h]\)|[a-h]\))\s*[A-Za-z]{3,}", p):
                    merged.append(p)
                else:
                    merged[-1] = (merged[-1] + " " + p).strip()
            return [m for m in merged if m]

    return [working]


def _classify_answer_visual_needs(
    block: AnswerBlock,
    *,
    min_confidence: float | None,
    has_handwritten_crop: bool,
) -> list[str]:
    """Determine generically whether an answer block requires multimodal visual verification."""
    reasons: list[str] = []
    txt = _strip_tags(block.answer_text_normalized)
    words = [w for w in re.findall(r"[A-Za-z0-9]+", txt)]

    if has_handwritten_crop:
        reasons.append("Answer contains an embedded handwritten-text image crop that Mathpix did not transcribe.")

    if min_confidence is not None and min_confidence < 0.45:
        reasons.append(f"Low OCR confidence ({min_confidence:.2f}) on handwritten lines.")

    for pat in _GARBLED_OCR_PATTERNS:
        if pat.search(txt):
            reasons.append(f"Suspicious OCR pattern detected ('{pat.pattern}').")
            break

    # Abrupt incomplete fragment (possible crossed-out attempt like "The principle on")
    if 0 < len(words) <= 5 and words[-1].lower() in _ABRUPT_END_WORDS and not block.image_assets:
        reasons.append(
            f"Abrupt incomplete fragment ending with '{words[-1]}'; check visually whether crossed out."
        )

    # Garbled / ambiguous identifier (e.g. "(a) (i) (a)" or blank label with diagram)
    if block.identifier_confidence in {"low", "uncertain"}:
        reasons.append(
            block.identifier_confidence_reason
            or "Answer identifier has low confidence and requires visual verification."
        )

    # Diagram-bearing answer should be visually verified to confirm drawing + selected choice
    if block.image_assets and block.content_type in {"diagram", "mixed"}:
        reasons.append("Answer includes a handwritten student drawing/diagram crop.")

    # Repeated/overwritten keywords often indicate manual corrections (e.g., "secondary ... thicker ... mary")
    if re.search(r"\b(secondary|primary)\b.*\b(mary|secondary|primary)\b", txt, re.IGNORECASE) or (
        block.crossed_out_content
    ):
        reasons.append("Possible handwritten strike-through or inline correction detected.")

    return list(dict.fromkeys(reasons))


def _infer_content_type(text: str, image_assets: list[str], math_exprs: list[str]) -> AnswerContentType:
    clean = _strip_tags(text)
    if not clean and image_assets:
        return "diagram"
    if not clean and not image_assets:
        return "empty"
    if re.match(r"^\(?[a-d]\)?\s*$", clean, re.IGNORECASE) or (
        len(clean) <= 45 and re.match(r"^\(?[a-d][).]\s*", clean, re.IGNORECASE)
    ):
        return "mixed" if image_assets else "mcq_choice"
    if image_assets:
        return "mixed"
    if math_exprs and len(clean) < 80:
        return "mathematical_working"
    return "text"


def _resolve_implicit_sub_label(
    answers: list[AnswerBlock],
) -> None:
    """Resolve sequential ambiguous sub-labels under the same parent (e.g., between 1.i and 1.iii -> 1.ii).

    Marks identifier_confidence='low' and requires_visual_verification=True so visual
    verification confirms rather than blindly trusting positional inference.
    """
    for idx, ans in enumerate(answers):
        if ans.normalized_question_label and ans.identifier_confidence != "low":
            continue
        if not ans.detected_parent_label:
            continue
        prev_sub = None
        next_sub = None
        if idx > 0 and answers[idx - 1].detected_parent_label == ans.detected_parent_label:
            prev_lbl = answers[idx - 1].normalized_question_label
            if "." in prev_lbl:
                prev_sub = prev_lbl.rsplit(".", 1)[-1]
        if idx + 1 < len(answers) and answers[idx + 1].detected_parent_label == ans.detected_parent_label:
            next_lbl = answers[idx + 1].normalized_question_label
            if "." in next_lbl:
                next_sub = next_lbl.rsplit(".", 1)[-1]

        if prev_sub in _ROMAN_LIST and next_sub in _ROMAN_LIST:
            p_i = _ROMAN_LIST.index(prev_sub)
            n_i = _ROMAN_LIST.index(next_sub)
            if n_i == p_i + 2:
                inferred = _ROMAN_LIST[p_i + 1]
                ans.normalized_question_label = f"{ans.detected_parent_label}.{inferred}"
                ans.identifier_confidence = "low"
                ans.identifier_confidence_reason = (
                    f"OCR identifier '{ans.detected_question_label}' was garbled; "
                    f"tentatively inferred '{ans.normalized_question_label}' from neighbours "
                    f"'{prev_sub}' and '{next_sub}' (requires visual verification)."
                )
                ans.requires_visual_verification = True
                if ans.identifier_confidence_reason not in ans.visual_verification_reasons:
                    ans.visual_verification_reasons.append(ans.identifier_confidence_reason)


def apply_answer_visual_verification(
    inventory: AnswerInventoryV4,
    *,
    verifier: VisualVerifier | None,
    page_renders: dict[int, Path] | None = None,
    images_by_name: dict[str, Path] | None = None,
    target_answer_ids: set[str] | None = None,
) -> list[str]:
    """Run targeted multimodal visual transcription on answer pages flagged for verification."""
    notes: list[str] = []
    if verifier is None or not verifier.enabled or not page_renders:
        return notes

    by_page: dict[int, list[AnswerBlock]] = {}
    for ans in inventory.answers:
        if target_answer_ids is not None and ans.answer_id not in target_answer_ids:
            continue
        if not ans.requires_visual_verification:
            continue
        page_num = ans.answer_page_numbers[0] if ans.answer_page_numbers else 1
        by_page.setdefault(page_num, []).append(ans)

    by_id = {a.answer_id: a for a in inventory.answers}
    for page_num, blocks in sorted(by_page.items()):
        page_img = page_renders.get(page_num)
        if page_img is None or not page_img.is_file():
            notes.append(f"Answer page {page_num} render unavailable for visual verification.")
            continue

        # Include all answer blocks on this page so the model sees full page context cleanly
        all_page_blocks = [
            a for a in inventory.answers if page_num in (a.answer_page_numbers or [1])
        ]
        summary_payload = [
            {
                "answer_id": a.answer_id,
                "detected_question_label": a.detected_question_label,
                "normalized_question_label": a.normalized_question_label,
                "answer_text_ocr": a.answer_text_normalized,
                "image_assets": a.image_assets,
                "crossed_out_ocr": a.crossed_out_content,
                "verification_reasons": a.visual_verification_reasons,
            }
            for a in all_page_blocks
        ]
        crop_paths: list[Path] = []
        if images_by_name:
            for a in blocks:
                for ref in a.image_assets:
                    if ref in images_by_name and images_by_name[ref] not in crop_paths:
                        crop_paths.append(images_by_name[ref])

        result, err = verifier.verify_answer_page_blocks(
            page_number=page_num,
            page_image_path=page_img,
            blocks_summary=summary_payload,
            extra_crop_paths=crop_paths[:3],
        )
        if err or not result:
            notes.append(f"Answer visual verification on page {page_num} skipped/failed: {err}")
            continue

        if result.get("teacher_total_marks_reference") and inventory.teacher_total_marks_reference is None:
            ref_marks = result["teacher_total_marks_reference"]
            inventory.teacher_total_marks_reference = (
                ref_marks if isinstance(ref_marks, dict) else {"raw": str(ref_marks)}
            )

        for item in result.get("verified_blocks") or []:
            aid = str(item.get("answer_id") or "").strip()
            ans = by_id.get(aid)
            if ans is None:
                continue

            v_trans = str(item.get("visual_transcription") or "").strip()
            if v_trans:
                ans.visual_transcription = v_trans
                ans.answer_text_final = v_trans

            v_lbl = str(item.get("detected_question_label") or "").strip()
            v_norm = str(item.get("normalized_question_label") or "").strip()
            if v_lbl:
                ans.detected_question_label = v_lbl
            if v_norm:
                ans.normalized_question_label = v_norm
                ans.identifier_confidence = "high"
                ans.identifier_confidence_reason = f"Confirmed visually on answer page {page_num}."

            v_state = str(item.get("answer_state") or "").strip().lower()
            allowed_states = {
                "answered",
                "partially_answered",
                "crossed_out",
                "diagram_only",
                "unreadable",
                "uncertain",
            }
            if v_state in allowed_states:
                ans.answer_state = v_state  # type: ignore[assignment]
                if v_state == "crossed_out":
                    ans.content_type = "crossed_out_fragment"

            for co in item.get("crossed_out_content") or []:
                co_str = str(co).strip()
                if co_str and co_str not in ans.crossed_out_content:
                    ans.crossed_out_content.append(co_str)

            for corr in item.get("corrections") or []:
                if isinstance(corr, dict):
                    ctype = str(corr.get("correction_type") or "other").strip().lower()
                    if ctype not in {"crossed_out", "overwritten", "inserted", "margin_replacement", "other"}:
                        ctype = "other"
                    ans.corrections.append(
                        AnswerCorrection(
                            original_text=str(corr.get("original_text") or "").strip(),
                            corrected_text=str(corr.get("corrected_text") or "").strip(),
                            correction_type=ctype,  # type: ignore[arg-type]
                            page_number=page_num,
                            note=str(corr.get("note") or "").strip(),
                        )
                    )

            for ta in item.get("teacher_annotations") or []:
                if isinstance(ta, dict):
                    atype = str(ta.get("annotation_type") or "other").strip().lower()
                    if atype not in {"tick", "cross", "marks_awarded", "comment", "correction", "circle", "other"}:
                        atype = "other"
                    marks_val = ta.get("marks_awarded")
                    try:
                        marks_num = float(marks_val) if marks_val is not None else None
                    except (TypeError, ValueError):
                        marks_num = None
                    ans.teacher_annotations.append(
                        TeacherAnnotation(
                            annotation_type=atype,  # type: ignore[arg-type]
                            text=str(ta.get("text") or "").strip(),
                            marks_awarded=marks_num,
                            page_number=page_num,
                            evidence_note=f"Visual inspection of page {page_num}",
                        )
                    )
                elif isinstance(ta, str) and ta.strip():
                    ans.teacher_annotations.append(
                        TeacherAnnotation(
                            annotation_type="other",
                            text=ta.strip(),
                            page_number=page_num,
                        )
                    )

            for uo in item.get("uncertain_observations") or []:
                uo_str = str(uo).strip()
                if uo_str and uo_str not in ans.uncertain_observations:
                    ans.uncertain_observations.append(uo_str)

            ans.visual_verification_used = True
            ans.requires_visual_verification = False
            ans.extraction_status = "visually_verified"
            ans.transcription_confidence = "high" if not ans.uncertain_observations else "medium"
            ans.transcription_confidence_reason = f"Visually verified against answer page {page_num}."
            notes.append(f"Visually verified {aid} (label={ans.normalized_question_label or ans.detected_question_label}) on page {page_num}.")

    return notes


def extract_answer_inventory(
    doc: NormalizedDocument,
    *,
    verifier: VisualVerifier | None = None,
    page_renders: dict[int, Path] | None = None,
    images_by_name: dict[str, Path] | None = None,
    version: int = 1,
) -> AnswerInventoryV4:
    """Stage A2 entry point: independently extract all student answer blocks."""
    page_widths: dict[int, float] = {
        pd.page_number: float(pd.width)
        for pd in doc.page_dimensions
        if pd.width is not None
    }
    asset_by_name: dict[str, TypedImageAsset] = {
        Path(a.storage_reference).name: a for a in doc.image_assets
    }

    answers: list[AnswerBlock] = []
    non_answer_blocks: list[NonAnswerBlock] = []
    warnings: list[str] = []
    student_name_present = False

    active_section: str | None = None
    active_parent: str | None = None
    seen_subs_under_parent: list[str] = []
    seen_alpha_under_parent: list[str] = []
    pending_parent_context: list[tuple[str, DocumentBlock, list[str]]] = []
    current_answer: AnswerBlock | None = None
    current_confs: list[float] = []
    current_has_hw_crop = False
    is_chemistry = (doc.metadata.get("subject_guess") or "").strip().lower() == "chemistry"
    anomaly_counter = 0

    def _build_id_candidates(
        *,
        ans_id: str,
        raw_label: str,
        norm_label: str,
        status: str,
        candidates: list[IdentifierCandidate],
        reasons: list[str],
        req_vis: bool,
    ) -> dict:
        rec = IdentifierCandidateRecord(
            answer_id=ans_id,
            raw_label=raw_label,
            normalized_label=norm_label,
            active_parent_candidates=[active_parent] if active_parent else [],
            candidate_interpretations=candidates,
            candidate_question_ids=list(
                dict.fromkeys(c.candidate_question_id for c in candidates if c.candidate_question_id)
            ),
            identifier_status=status,  # type: ignore[arg-type]
            requires_visual_verification=req_vis,
            reasons=reasons,
        )
        return rec.model_dump()

    def _finalize_current() -> None:
        nonlocal current_answer, current_confs, current_has_hw_crop, anomaly_counter
        if current_answer is None:
            return
        if not is_chemistry:
            for sm in _SMILES_TAG_RE.finditer(current_answer.answer_text_raw or ""):
                anomaly_counter += 1
                an = OCRModalityAnomaly(
                    anomaly_id=f"anom_{anomaly_counter:03d}",
                    document_type="answer_script",
                    answer_id=current_answer.answer_id,
                    anomaly_type="chemical_smiles_in_non_chemistry",
                    raw_excerpt=sm.group(0)[:120],
                    page_number=current_answer.answer_page_numbers[0] if current_answer.answer_page_numbers else None,
                    requires_visual_verification=True,
                )
                current_answer.ocr_anomalies.append(an.model_dump())
                current_answer.requires_visual_verification = True
                current_answer.visual_verification_reasons.append(
                    f"Unexpected chemical SMILES markup detected in non-chemistry answer: {sm.group(0)[:60]}"
                )
        clean = _strip_tags(current_answer.answer_text_normalized)
        current_answer.answer_text_final = (
            current_answer.visual_transcription or clean
        )
        current_answer.content_type = _infer_content_type(
            current_answer.answer_text_normalized,
            current_answer.image_assets,
            current_answer.math_expressions,
        )
        min_conf = min(current_confs) if current_confs else None
        if min_conf is not None:
            if min_conf >= 0.70:
                current_answer.transcription_confidence = "high"
            elif min_conf >= 0.40:
                current_answer.transcription_confidence = "medium"
            else:
                current_answer.transcription_confidence = "low"
            current_answer.transcription_confidence_reason = f"Min OCR line confidence={min_conf:.2f}."

        if not clean and current_answer.image_assets:
            current_answer.answer_state = "diagram_only"
        elif not clean and not current_answer.image_assets:
            current_answer.answer_state = "uncertain"

        reasons = _classify_answer_visual_needs(
            current_answer,
            min_confidence=min_conf,
            has_handwritten_crop=current_has_hw_crop,
        )
        if reasons:
            current_answer.requires_visual_verification = True
            current_answer.visual_verification_reasons = list(
                dict.fromkeys(current_answer.visual_verification_reasons + reasons)
            )
            current_answer.extraction_status = "needs_visual_verification"

        # Bind image assets to this answer_id
        for im_name in current_answer.image_assets:
            asset = asset_by_name.get(im_name)
            if asset:
                asset.associated_answer_id = current_answer.answer_id

        answers.append(current_answer)
        current_answer = None
        current_confs = []
        current_has_hw_crop = False

    def _start_answer(
        *,
        detected_label: str,
        normalized_label: str,
        parent_label: str | None,
        section_label: str | None,
        raw_text: str,
        norm_text: str,
        blk: DocumentBlock,
        img_names: list[str],
        id_conf: ConfidenceIndicator,
        id_reason: str,
        id_candidates_dict: dict | None = None,
        force_visual: bool = False,
        visual_reason: str = "",
    ) -> None:
        nonlocal current_answer, current_confs, current_has_hw_crop, pending_parent_context
        _finalize_current()
        ans_id = f"ans_{len(answers) + 1:03d}"

        prefix_raw_parts: list[str] = []
        prefix_norm_parts: list[str] = []
        prefix_regions: list[SourceRegionV4] = []
        prefix_line_ids: list[str] = []
        prefix_pages: list[int] = []
        prefix_imgs: list[str] = []
        if pending_parent_context and parent_label == active_parent:
            for ptxt, pblk, pimgs in pending_parent_context:
                if ptxt:
                    prefix_raw_parts.append(ptxt)
                    prefix_norm_parts.append(ptxt)
                prefix_regions.append(
                    SourceRegionV4(
                        document_type=pblk.document_type,
                        document_id=pblk.document_id,
                        page_number=pblk.page_number,
                        line_ids=list(pblk.source_line_ids),
                        block_ids=[pblk.block_id],
                        bounding_box=pblk.bounding_box,
                    )
                )
                prefix_line_ids.extend(pblk.source_line_ids)
                if pblk.page_number:
                    prefix_pages.append(pblk.page_number)
                prefix_imgs.extend(pimgs)
            pending_parent_context = []

        combined_raw = "\n".join(prefix_raw_parts + ([raw_text.strip()] if raw_text.strip() else [])).strip()
        combined_norm = "\n".join(prefix_norm_parts + ([norm_text.strip()] if norm_text.strip() else [])).strip()
        all_regions = prefix_regions + [
            SourceRegionV4(
                document_type=blk.document_type,
                document_id=blk.document_id,
                page_number=blk.page_number,
                line_ids=list(blk.source_line_ids),
                block_ids=[blk.block_id],
                bounding_box=blk.bounding_box,
            )
        ]
        all_lines = list(dict.fromkeys(prefix_line_ids + list(blk.source_line_ids)))
        all_pages = sorted(set(prefix_pages + ([blk.page_number] if blk.page_number else [])))
        all_imgs = list(dict.fromkeys(prefix_imgs + list(img_names)))

        if id_candidates_dict is not None:
            id_candidates_dict = dict(id_candidates_dict)
            id_candidates_dict["answer_id"] = ans_id

        current_answer = AnswerBlock(
            answer_id=ans_id,
            detected_question_label=detected_label,
            normalized_question_label=normalized_label,
            detected_parent_label=parent_label,
            detected_section_label=section_label,
            answer_text_raw=combined_raw,
            answer_text_normalized=combined_norm,
            source_regions=all_regions,
            source_line_ids=all_lines,
            answer_page_numbers=all_pages,
            image_assets=all_imgs,
            math_expressions=extract_math_expressions(combined_raw),
            identifier_confidence=id_conf,
            identifier_confidence_reason=id_reason,
            requires_visual_verification=force_visual,
            visual_verification_reasons=[visual_reason] if visual_reason else [],
            reading_order=blk.reading_order,
            identifier_candidates=id_candidates_dict,
        )
        current_confs = [blk.confidence] if blk.confidence is not None else []
        current_has_hw_crop = any(
            (asset_by_name.get(im) and asset_by_name[im].asset_role == "handwritten_text_region")
            for im in all_imgs
        )

    def _append_to_current(raw_text: str, norm_text: str, blk: DocumentBlock, img_names: list[str]) -> None:
        nonlocal current_has_hw_crop
        if current_answer is None:
            has_parent = bool(active_parent)
            _start_answer(
                detected_label=f"Q{active_parent}" if has_parent else "",
                normalized_label=active_parent or "",
                parent_label=active_parent,
                section_label=active_section,
                raw_text=raw_text,
                norm_text=norm_text,
                blk=blk,
                img_names=img_names,
                id_conf="high" if has_parent else "uncertain",
                id_reason=(
                    f"Follows standalone heading Q{active_parent} directly."
                    if has_parent
                    else "Unnumbered answer content."
                ),
            )
            return
        if raw_text.strip():
            current_answer.answer_text_raw = (current_answer.answer_text_raw + "\n" + raw_text.strip()).strip()
        if norm_text.strip():
            current_answer.answer_text_normalized = (
                current_answer.answer_text_normalized + "\n" + norm_text.strip()
            ).strip()
        current_answer.source_line_ids = list(
            dict.fromkeys(current_answer.source_line_ids + blk.source_line_ids)
        )
        if blk.page_number and blk.page_number not in current_answer.answer_page_numbers:
            current_answer.answer_page_numbers.append(blk.page_number)
        current_answer.image_assets = list(dict.fromkeys(current_answer.image_assets + img_names))
        current_answer.math_expressions = list(
            dict.fromkeys(current_answer.math_expressions + extract_math_expressions(raw_text))
        )
        current_answer.source_regions.append(
            SourceRegionV4(
                document_type=blk.document_type,
                document_id=blk.document_id,
                page_number=blk.page_number,
                line_ids=list(blk.source_line_ids),
                block_ids=[blk.block_id],
                bounding_box=blk.bounding_box,
            )
        )
        if blk.confidence is not None:
            current_confs.append(blk.confidence)
        if any(
            (asset_by_name.get(im) and asset_by_name[im].asset_role == "handwritten_text_region")
            for im in img_names
        ):
            current_has_hw_crop = True

    blocks = doc.blocks
    for idx, blk in enumerate(blocks):
        if blk.block_type in {"document_header", "continuation_header"} or (
            blk.page_number and blk.page_number > 1 and is_continuation_cover_sheet_line(blk.normalized_text)
        ):
            low = blk.normalized_text.lower()
            if any(k in low for k in ("name", "roll", "maity")):
                student_name_present = True
            is_cont = blk.block_type == "continuation_header" or (blk.page_number is not None and blk.page_number > 1 and (answers or current_answer is not None))
            non_answer_blocks.append(
                NonAnswerBlock(
                    block_id=blk.block_id,
                    classification=(
                        "continuation_header"
                        if is_cont
                        else (
                            "invigilator_signature"
                            if ("signature" in low or "examiner" in low)
                            else ("student_metadata" if any(k in low for k in ("name", "class", "subject", "sec")) else "document_header")
                        )
                    ),
                    text_redacted=_redact_pii_line(blk.normalized_text),
                    page_numbers=[blk.page_number] if blk.page_number else [],
                    source_line_ids=list(blk.source_line_ids),
                    image_assets=list(blk.image_refs),
                    reason=(
                        "Repeated continuation answer-sheet cover header stripped without breaking active question continuity."
                        if is_cont
                        else "Cover-sheet / document header content prior to student answers."
                    ),
                )
            )
            continue

        if blk.block_type == "section_heading":
            _finalize_current()
            pid = parse_identifier(blk.normalized_text)
            active_section = pid.section_id or blk.normalized_text.strip()
            active_parent = None
            seen_subs_under_parent = []
            seen_alpha_under_parent = []
            pending_parent_context = []
            continue

        # Handle Mathpix tabular blocks in handwritten answer scripts (e.g., Question 2 header + Given block beside right-margin rough work)
        if blk.block_type == "table_row":
            cells = [c.strip() for c in (blk.structural_context.get("cells_normalized") or blk.structural_context.get("cells") or [])]
            if not cells:
                cells = [c.strip() for c in blk.normalized_text.split("|")]
            # Check if any primary cell declares a Section or Parent Question heading
            handled_table_row = False
            for _c_idx, cell_txt in enumerate(cells[:2]):
                if not cell_txt:
                    continue
                cpid = parse_identifier(cell_txt)
                if cpid.kind == "section":
                    _finalize_current()
                    active_section = cpid.section_id or cell_txt
                    active_parent = None
                    seen_subs_under_parent = []
                    seen_alpha_under_parent = []
                    pending_parent_context = []
                    handled_table_row = True
                    break
                sp_m = _STANDALONE_PARENT_RE.match(cell_txt)
                if sp_m:
                    _finalize_current()
                    active_parent = sp_m.group(1)
                    seen_subs_under_parent = []
                    seen_alpha_under_parent = []
                    pending_parent_context = []
                    handled_table_row = True
                    break
            if handled_table_row:
                continue
            # Otherwise keep the primary left cell (skipping right-column scratchpad rough work)
            primary_cell = cells[0] if cells else ""
            if primary_cell and not re.match(r"^(?:\d{1,3}|x[a-z0-9^]+|s\d+\.?)$", primary_cell, re.IGNORECASE):
                if active_parent and current_answer is None:
                    pending_parent_context.append((primary_cell, blk, list(blk.image_refs)))
                else:
                    _append_to_current(primary_cell, _strip_tags(primary_cell), blk, list(blk.image_refs))
            else:
                non_answer_blocks.append(
                    NonAnswerBlock(
                        block_id=blk.block_id,
                        classification="margin_noise",
                        text_redacted=blk.normalized_text[:100],
                        page_numbers=[blk.page_number] if blk.page_number else [],
                        source_line_ids=list(blk.source_line_ids),
                        image_assets=list(blk.image_refs),
                        reason="Margin rough-work / tabular scratchpad row.",
                    )
                )
            continue

        # Check standalone diagram/image block
        if blk.block_type == "student_drawing" and not _strip_tags(blk.normalized_text):
            kept_imgs: list[str] = []
            for im_name in blk.image_refs:
                asset = asset_by_name.get(im_name)
                if _is_right_margin_annotation(asset, page_widths):
                    if asset:
                        asset.asset_role = "teacher_annotation"
                    non_answer_blocks.append(
                        NonAnswerBlock(
                            block_id=f"{blk.block_id}_{im_name[:8]}",
                            classification="margin_noise",
                            text_redacted="[Right-margin teacher annotation/mark crop]",
                            page_numbers=[blk.page_number] if blk.page_number else [],
                            source_line_ids=list(blk.source_line_ids),
                            image_assets=[im_name],
                            reason="Small crop in right margin (x >= 65% of page width); classified as teacher annotation.",
                        )
                    )
                else:
                    kept_imgs.append(im_name)
            if kept_imgs:
                _append_to_current("", "", blk, kept_imgs)
            continue

        next_is_diagram = (
            idx + 1 < len(blocks)
            and blocks[idx + 1].block_type == "student_drawing"
            and not _strip_tags(blocks[idx + 1].normalized_text)
        )

        # Preserve LaTeX list-item label if present (e.g. \item[Q4)], \item[(a)])
        item_label = str(blk.structural_context.get("item_label_normalized") or "").strip()
        segments = _segment_single_text(blk.normalized_text, next_block_is_diagram=next_is_diagram)

        for seg_idx, seg in enumerate(segments):
            seg_imgs = _extract_tags(seg) if seg_idx > 0 else list(blk.image_refs)
            # Filter right-margin teacher annotation crops out of student image list
            student_imgs: list[str] = []
            for im_name in seg_imgs:
                asset = asset_by_name.get(im_name)
                if _is_right_margin_annotation(asset, page_widths):
                    if asset:
                        asset.asset_role = "teacher_annotation"
                else:
                    student_imgs.append(im_name)

            seg_no_tags = _strip_tags(seg)
            if not seg_no_tags and not student_imgs:
                continue

            # Ignore pure LaTeX display-math delimiter lines or pure underline lines
            if seg_no_tags in {"\\[", "\\]", "\\begin{aligned}", "\\end{aligned}", "\\_\\_\\_\\_"}:
                if current_answer is not None:
                    _append_to_current(seg, "", blk, student_imgs)
                continue

            # Ignore isolated short OCR-noise fragments on continuation-header boundary (e.g. "I T BJ, K", "U)\"one of the.")
            if active_parent and re.match(r"^[Uu]\)\s*[\"']?one\s+of\s+the\.?$", seg_no_tags):
                if current_answer is not None:
                    current_answer.crossed_out_content.append(seg_no_tags)
                continue

            # 0. Embedded Section heading inside a segment
            seg_pid = parse_identifier(seg_no_tags)
            if seg_pid.kind == "section":
                _finalize_current()
                active_section = seg_pid.section_id or seg_no_tags
                active_parent = None
                seen_subs_under_parent = []
                seen_alpha_under_parent = []
                pending_parent_context = []
                continue

            # 1. Standalone parent heading: "Question - 1", "Q6)", "Q7)", "Question 5:"
            sp_m = _STANDALONE_PARENT_RE.match(seg_no_tags)
            if sp_m:
                _finalize_current()
                active_parent = sp_m.group(1)
                seen_subs_under_parent = []
                seen_alpha_under_parent = []
                pending_parent_context = []
                continue

            # 2. Compound start: "1) i) in the vertically downward direction"
            comp_m = _START_COMPOUND_RE.match(seg_no_tags)
            if comp_m:
                pnum = comp_m.group(1)
                sub = comp_m.group(2).lower()
                body = comp_m.group(3).strip()
                if active_parent != pnum:
                    seen_subs_under_parent = []
                    seen_alpha_under_parent = []
                    pending_parent_context = []
                active_parent = pnum
                seen_subs_under_parent.append(sub)
                canon = f"{active_parent}.{sub}"
                _start_answer(
                    detected_label=f"{pnum}) {sub})",
                    normalized_label=canon,
                    parent_label=active_parent,
                    section_label=active_section,
                    raw_text=seg,
                    norm_text=body,
                    blk=blk,
                    img_names=student_imgs,
                    id_conf="high",
                    id_reason="Explicit compound parent+subquestion label.",
                )
                continue

            # 3. Explicit parent start with answer body: "Q3) Soft iron...", "Question 9 (B) 1110°", "Qrestion \" 7 C = 1000"
            par_m = _START_PARENT_RE.match(seg_no_tags)
            if par_m:
                pnum = par_m.group(1)
                body = par_m.group(2).strip()
                active_parent = pnum
                seen_subs_under_parent = []
                seen_alpha_under_parent = []
                pending_parent_context = []
                _start_answer(
                    detected_label=item_label or f"Q{pnum}",
                    normalized_label=active_parent,
                    parent_label=active_parent,
                    section_label=active_section,
                    raw_text=seg,
                    norm_text=body,
                    blk=blk,
                    img_names=student_imgs,
                    id_conf="high",
                    id_reason="Explicit question label.",
                )
                continue

            # 4. Garbled sub-marker cluster separated before a diagram row (e.g. "(a) (i) (a)")
            if _TRAILING_GARBLED_SUB_RE.fullmatch(" " + seg_no_tags) and active_parent:
                _start_answer(
                    detected_label=seg_no_tags,
                    normalized_label="",
                    parent_label=active_parent,
                    section_label=active_section,
                    raw_text=seg,
                    norm_text=seg_no_tags,
                    blk=blk,
                    img_names=student_imgs,
                    id_conf="low",
                    id_reason=f"Garbled OCR subquestion label '{seg_no_tags}' before diagram crop.",
                )
                continue

            # 5. Subquestion start under active_parent (Roman i/ii/iii/iv, OCR-noisy in)/iii), or Alpha a/b)
            rom_m = _START_SUB_ROMAN_RE.match(seg_no_tags) if active_parent else None
            ocr_iii_m = (
                _START_SUB_OCR_III_RE.match(seg_no_tags)
                if (active_parent and not rom_m and "ii" in seen_subs_under_parent and "iii" not in seen_subs_under_parent)
                else None
            )
            alp_m = _START_SUB_ALPHA_RE.match(seg_no_tags) if active_parent else None

            if rom_m:
                sub = rom_m.group(1).lower()
                body = rom_m.group(2).strip()
                # If OCR misread 'iii)' as '(ii)' right after 'ii' under the same parent (e.g. Q2.iii),
                # preserve BOTH candidates instead of silently duplicating ii!
                if sub == "ii" and "ii" in seen_subs_under_parent and "iii" not in seen_subs_under_parent:
                    inferred_sub = "iii"
                    canon = f"{active_parent}.{inferred_sub}"
                    seen_subs_under_parent.append(inferred_sub)
                    cands = [
                        IdentifierCandidate(
                            interpretation_type="roman_subquestion",
                            candidate_question_id=canon,
                            candidate_parent_id=active_parent,
                            candidate_sub_label=inferred_sub,
                            plausibility="high",
                            reason=f"Repeated '{sub})' immediately after '{active_parent}.ii' suggests OCR misread 'iii)' as '{sub})'.",
                        ),
                        IdentifierCandidate(
                            interpretation_type="roman_subquestion",
                            candidate_question_id=f"{active_parent}.ii",
                            candidate_parent_id=active_parent,
                            candidate_sub_label="ii",
                            plausibility="low",
                            reason=f"Literal OCR label '{sub})' under Q{active_parent}.",
                        ),
                    ]
                    _start_answer(
                        detected_label=f"({sub})",
                        normalized_label=canon,
                        parent_label=active_parent,
                        section_label=active_section,
                        raw_text=seg,
                        norm_text=body,
                        blk=blk,
                        img_names=student_imgs,
                        id_conf="medium",
                        id_reason=f"Repeated Roman '{sub})' after Q{active_parent}.ii; candidate Q{canon} requires visual verification.",
                        id_candidates_dict=_build_id_candidates(
                            ans_id="",
                            raw_label=f"({sub})",
                            norm_label=canon,
                            status="ambiguous",
                            candidates=cands,
                            reasons=[cands[0].reason],
                            req_vis=True,
                        ),
                        force_visual=True,
                        visual_reason=f"Verify whether label '({sub})' after Q{active_parent}.ii is handwritten 'iii)'.",
                    )
                    continue

                canon = f"{active_parent}.{sub}"
                seen_subs_under_parent.append(sub)
                _start_answer(
                    detected_label=f"{sub})",
                    normalized_label=canon,
                    parent_label=active_parent,
                    section_label=active_section,
                    raw_text=seg,
                    norm_text=body,
                    blk=blk,
                    img_names=student_imgs,
                    id_conf="high",
                    id_reason=f"Explicit Roman subquestion label under Q{active_parent}.",
                )
                continue

            if ocr_iii_m:
                raw_prefix = seg_no_tags.split()[0]
                body = ocr_iii_m.group(1).strip()
                canon = f"{active_parent}.iii"
                seen_subs_under_parent.append("iii")
                cands = [
                    IdentifierCandidate(
                        interpretation_type="roman_subquestion",
                        candidate_question_id=canon,
                        candidate_parent_id=active_parent,
                        candidate_sub_label="iii",
                        plausibility="high",
                        reason=f"OCR token '{raw_prefix}' immediately after Q{active_parent}.ii likely represents handwritten 'iii)'.",
                    ),
                ]
                _start_answer(
                    detected_label=raw_prefix,
                    normalized_label=canon,
                    parent_label=active_parent,
                    section_label=active_section,
                    raw_text=seg,
                    norm_text=body,
                    blk=blk,
                    img_names=student_imgs,
                    id_conf="medium",
                    id_reason=f"OCR-distorted Roman subquestion '{raw_prefix}' under Q{active_parent}.",
                    id_candidates_dict=_build_id_candidates(
                        ans_id="",
                        raw_label=raw_prefix,
                        norm_label=canon,
                        status="ambiguous",
                        candidates=cands,
                        reasons=[cands[0].reason],
                        req_vis=True,
                    ),
                    force_visual=True,
                    visual_reason=f"Verify OCR-distorted subquestion marker '{raw_prefix}' under Q{active_parent}.",
                )
                continue

            if alp_m:
                sub = (alp_m.group(1) or alp_m.group(2)).lower()
                body = alp_m.group(3).strip()
                # Distinguish MCQ option selection (e.g. "Question 6" -> "(B) 8.0%" or "Question 8" -> "(D) 1/2")
                # from genuine alphabetic subquestions (e.g. "Q5" -> "a) ..." then "b) ..."):
                looks_like_mcq_choice = (
                    (current_answer is None and sub != "a" and not seen_alpha_under_parent)
                    or (current_answer is None and bool(_MCQ_VALUE_BODY_RE.match(body)))
                )
                if not looks_like_mcq_choice:
                    canon = f"{active_parent}.{sub}"
                    if (
                        current_answer is not None
                        and current_answer.normalized_question_label == canon
                        and len(_strip_tags(current_answer.answer_text_normalized).split()) <= 5
                    ):
                        abandoned = _strip_tags(current_answer.answer_text_normalized)
                        current_answer.crossed_out_content.append(abandoned)
                        current_answer.answer_text_raw = (current_answer.answer_text_raw + "\n" + seg).strip()
                        current_answer.answer_text_normalized = body
                        current_answer.source_line_ids = list(
                            dict.fromkeys(current_answer.source_line_ids + blk.source_line_ids)
                        )
                        current_answer.requires_visual_verification = True
                        current_answer.visual_verification_reasons.append(
                            f"Repeated label '{canon}' after short fragment '{abandoned}'; verify crossed-out line."
                        )
                        continue

                    seen_alpha_under_parent.append(sub)
                    _start_answer(
                        detected_label=item_label or f"({sub})",
                        normalized_label=canon,
                        parent_label=active_parent,
                        section_label=active_section,
                        raw_text=seg,
                        norm_text=body,
                        blk=blk,
                        img_names=student_imgs,
                        id_conf="high",
                        id_reason=f"Explicit alphabetic subquestion label under Q{active_parent}.",
                    )
                    continue

            # 6. Bare numeric start at line start ("1.", "1)", "11.", "11)", "4)")
            bn_m = _START_BARE_NUM_RE.match(seg_no_tags)
            if bn_m:
                pnum = bn_m.group(1)
                body = bn_m.group(2).strip()

                # Guard A: Mathpix misreading '∴' (therefore) as '1.' mid-solution under an active subquestion
                if (
                    pnum == "1"
                    and current_answer is not None
                    and active_parent is not None
                    and seen_subs_under_parent
                    and _CONTINUATION_THEREFORE_CUE_RE.match(body)
                ):
                    _append_to_current(seg, seg_no_tags, blk, student_imgs)
                    continue

                # Guard B: Under active_parent, bare "1."/"1)" starts Roman subquestion "i" (preserving parent "1" as low candidate!)
                if active_parent is not None and pnum == "1":
                    canon = f"{active_parent}.i"
                    # Repeated "1)" after short crossed-out fragment (e.g. "1) The probability to get a prime number" -> "1) Prime number...")
                    if (
                        current_answer is not None
                        and current_answer.normalized_question_label == canon
                        and len(_strip_tags(current_answer.answer_text_normalized).split()) <= 10
                    ):
                        abandoned = _strip_tags(current_answer.answer_text_normalized)
                        current_answer.crossed_out_content.append(abandoned)
                        current_answer.answer_text_raw = (current_answer.answer_text_raw + "\n" + seg).strip()
                        current_answer.answer_text_normalized = body
                        current_answer.source_line_ids = list(
                            dict.fromkeys(current_answer.source_line_ids + blk.source_line_ids)
                        )
                        current_answer.requires_visual_verification = True
                        current_answer.visual_verification_reasons.append(
                            f"Repeated subquestion '1)' under Q{active_parent} after short line '{abandoned}'; verify crossed-out line."
                        )
                        continue
                    if "i" not in seen_subs_under_parent:
                        seen_subs_under_parent.append("i")
                        cands = [
                            IdentifierCandidate(
                                interpretation_type="roman_subquestion",
                                candidate_question_id=canon,
                                candidate_parent_id=active_parent,
                                candidate_sub_label="i",
                                plausibility="high",
                                reason=f"Bare '1)' directly under active parent Q{active_parent} commonly represents Roman 'I)' / 'i)'.",
                            ),
                            IdentifierCandidate(
                                interpretation_type="bare_number_parent",
                                candidate_question_id="1",
                                candidate_parent_id="1",
                                plausibility="low",
                                reason="Literal bare number '1'.",
                            ),
                        ]
                        _start_answer(
                            detected_label="1)",
                            normalized_label=canon,
                            parent_label=active_parent,
                            section_label=active_section,
                            raw_text=seg,
                            norm_text=body,
                            blk=blk,
                            img_names=student_imgs,
                            id_conf="medium",
                            id_reason=f"Bare '1)' under active parent Q{active_parent} interpreted as candidate subquestion {canon}.",
                            id_candidates_dict=_build_id_candidates(
                                ans_id="",
                                raw_label="1)",
                                norm_label=canon,
                                status="ambiguous",
                                candidates=cands,
                                reasons=[cands[0].reason],
                                req_vis=True,
                            ),
                            force_visual=True,
                            visual_reason=f"Verify bare '1)' under Q{active_parent} is subquestion (i).",
                        )
                        continue

                # Guard C: Under active_parent after subquestion 'i', bare "11."/"11)" is ambiguous: Roman "ii" vs Parent "11"!
                if active_parent is not None and pnum == "11" and "i" in seen_subs_under_parent and "ii" not in seen_subs_under_parent:
                    canon = f"{active_parent}.ii"
                    seen_subs_under_parent.append("ii")
                    cands = [
                        IdentifierCandidate(
                            interpretation_type="ambiguous_roman_vs_parent",
                            candidate_question_id=canon,
                            candidate_parent_id=active_parent,
                            candidate_sub_label="ii",
                            plausibility="high",
                            reason=f"Bare '11)' immediately following Q{active_parent}.i is a classic OCR confusion for handwritten Roman 'II)' / 'ii)'.",
                        ),
                        IdentifierCandidate(
                            interpretation_type="bare_number_parent",
                            candidate_question_id="11",
                            candidate_parent_id="11",
                            plausibility="medium",
                            reason="Literal parent question number 11 (valid if exam contains Q11).",
                        ),
                    ]
                    _start_answer(
                        detected_label="11)",
                        normalized_label=canon,
                        parent_label=active_parent,
                        section_label=active_section,
                        raw_text=seg,
                        norm_text=body,
                        blk=blk,
                        img_names=student_imgs,
                        id_conf="low",
                        id_reason=f"Ambiguous bare '11)' after Q{active_parent}.i (candidates: {canon} vs parent 11).",
                        id_candidates_dict=_build_id_candidates(
                            ans_id="",
                            raw_label="11)",
                            norm_label=canon,
                            status="ambiguous",
                            candidates=cands,
                            reasons=[cands[0].reason, cands[1].reason],
                            req_vis=True,
                        ),
                        force_visual=True,
                        visual_reason=f"Verify whether handwritten '11)' after Q{active_parent}.i is Roman 'II)' or Question 11.",
                    )
                    continue

                # Guard D: Under active_parent after subquestion 'i', bare "4)" (common OCR misread of handwritten "ii)" / "II)")
                if active_parent is not None and pnum == "4" and "i" in seen_subs_under_parent and "ii" not in seen_subs_under_parent:
                    canon = f"{active_parent}.ii"
                    seen_subs_under_parent.append("ii")
                    cands = [
                        IdentifierCandidate(
                            interpretation_type="ambiguous_roman_vs_parent",
                            candidate_question_id=canon,
                            candidate_parent_id=active_parent,
                            candidate_sub_label="ii",
                            plausibility="medium",
                            reason=f"Bare '4)' immediately following Q{active_parent}.i may be OCR confusion for handwritten 'ii)' / 'II)'.",
                        ),
                        IdentifierCandidate(
                            interpretation_type="bare_number_parent",
                            candidate_question_id="4",
                            candidate_parent_id="4",
                            plausibility="medium",
                            reason="Literal bare parent question 4.",
                        ),
                    ]
                    _start_answer(
                        detected_label="4)",
                        normalized_label=canon,
                        parent_label=active_parent,
                        section_label=active_section,
                        raw_text=seg,
                        norm_text=body,
                        blk=blk,
                        img_names=student_imgs,
                        id_conf="low",
                        id_reason=f"Ambiguous bare '4)' after Q{active_parent}.i (candidates: {canon} vs parent 4).",
                        id_candidates_dict=_build_id_candidates(
                            ans_id="",
                            raw_label="4)",
                            norm_label=canon,
                            status="ambiguous",
                            candidates=cands,
                            reasons=[cands[0].reason, cands[1].reason],
                            req_vis=True,
                        ),
                        force_visual=True,
                        visual_reason=f"Verify whether handwritten '4)' after Q{active_parent}.i is Roman 'ii)' or Question 4.",
                    )
                    continue

                # Standard bare numeric parent start (when no active parent or clearly a new question number)
                if active_parent is None or int(pnum) != int(active_parent.split(".")[-1]):
                    active_parent = pnum
                    seen_subs_under_parent = []
                    seen_alpha_under_parent = []
                    pending_parent_context = []
                    cands = [
                        IdentifierCandidate(
                            interpretation_type="bare_number_parent",
                            candidate_question_id=active_parent,
                            candidate_parent_id=active_parent,
                            plausibility="medium",
                            reason=f"Bare numeric prefix '{pnum})' at line start.",
                        )
                    ]
                    _start_answer(
                        detected_label=f"{pnum})",
                        normalized_label=active_parent,
                        parent_label=active_parent,
                        section_label=active_section,
                        raw_text=seg,
                        norm_text=body,
                        blk=blk,
                        img_names=student_imgs,
                        id_conf="medium",
                        id_reason="Bare numeric prefix at line start.",
                        id_candidates_dict=_build_id_candidates(
                            ans_id="",
                            raw_label=f"{pnum})",
                            norm_label=active_parent,
                            status="unambiguous",
                            candidates=cands,
                            reasons=[],
                            req_vis=False,
                        ),
                    )
                    continue

            # 7. If we are right after a standalone parent heading (e.g. Question 1: or Question 5:)
            #    and the student copied the question stem / sample space BEFORE writing subquestion 1) / i),
            #    hold it as pending_parent_context unless it's clearly a direct answer (like an MCQ choice)!
            if (
                active_parent is not None
                and current_answer is None
                and not _START_SUB_ALPHA_RE.match(seg_no_tags)
                and any(
                    cue in seg_no_tags.lower()
                    for cue in (
                        "a box contains",
                        "sample space",
                        "each of the letters",
                        "total number of letters",
                        "according to the problem",
                        "authorizes",
                        "avi orizes",
                    )
                )
            ):
                pending_parent_context.append((seg_no_tags, blk, student_imgs))
                continue

            # 8. Continuation of active answer
            _append_to_current(seg, seg_no_tags, blk, student_imgs)

    _finalize_current()
    _resolve_implicit_sub_label(answers)

    associated_names = {im for a in answers for im in a.image_assets} | {
        im for nb in non_answer_blocks for im in nb.image_assets
    }
    unassociated = [
        Path(a.storage_reference).name
        for a in doc.image_assets
        if Path(a.storage_reference).name not in associated_names
    ]

    inventory = AnswerInventoryV4(
        version=version,
        document_id=doc.document_id,
        student_name_present=student_name_present,
        answers=answers,
        non_answer_blocks=non_answer_blocks,
        image_assets=list(doc.image_assets),
        unassociated_image_assets=unassociated,
        extraction_warnings=warnings,
    )

    vis_notes = apply_answer_visual_verification(
        inventory,
        verifier=verifier,
        page_renders=page_renders,
        images_by_name=images_by_name,
    )
    if vis_notes:
        inventory.extraction_warnings.extend(vis_notes)

    return inventory
