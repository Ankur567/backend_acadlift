"""Stage A0.5 — Examination Preflight (AcadLift V4.2).

Deterministically inspects normalized question paper & answer script documents
BEFORE question extraction, answer segmentation, budget allocation, and syllabus
selection so downstream stages NEVER blindly assume Physics, tabular layouts,
or fixed verification budgets.
"""

from __future__ import annotations

import re
from typing import Any

from app.analysis.schemas_v4 import NormalizedDocument
from app.analysis.schemas_v4_2 import (
    DocumentCharacteristics,
    ExaminationPreflight,
    PreflightField,
)

_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:Section|Part|Group)\s*[-:.]?\s*([A-Z0-9]+)\b(.*)$",
    re.IGNORECASE,
)
_MARKS_EACH_RE = re.compile(
    r"\(\s*(\d+(?:\.\d+)?)\s*marks?\s+each\s*\)|\b(\d+(?:\.\d+)?)\s*marks?\s+each\b",
    re.IGNORECASE,
)
_MCQ_HINT_RE = re.compile(
    r"\b(?:choose\s+the\s+correct|multiple\s+choice|tick\s+the\s+correct|select\s+the\s+correct|mcq)\b",
    re.IGNORECASE,
)
_SMILES_RE = re.compile(r"<\s*smiles\s*>.*?</\s*smiles\s*>", re.IGNORECASE | re.DOTALL)
_BOARD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ICSE", re.compile(r"\b(?:ICSE|CISCE|I\.C\.S\.E\.?)\b", re.IGNORECASE)),
    ("ISC", re.compile(r"\b(?:ISC|I\.S\.C\.?)\b", re.IGNORECASE)),
    ("CBSE", re.compile(r"\b(?:CBSE|C\.B\.S\.E\.?)\b", re.IGNORECASE)),
    ("IB", re.compile(r"\b(?:International\s+Baccalaureate|IB\s+Diploma)\b", re.IGNORECASE)),
    ("IGCSE", re.compile(r"\b(?:IGCSE|Cambridge)\b", re.IGNORECASE)),
)
_CONTINUATION_HEADER_TOKENS = (
    "examination",
    "roll no",
    "subject",
    "signature of invigilator",
    "sheet no",
    "higher secondary",
    "school",
    "class",
)

_CANONICAL_SUBJECTS: dict[str, str] = {
    "math": "Mathematics",
    "maths": "Mathematics",
    "mathematics": "Mathematics",
    "mathemanc": "Mathematics",
    "mathematic": "Mathematics",
    "physics": "Physics",
    "chemistry": "Chemistry",
    "biology": "Biology",
    "science": "Science",
    "english": "English",
    "history": "History",
    "geography": "Geography",
    "economics": "Economics",
    "computer": "Computer Applications",
    "computer applications": "Computer Applications",
    "computer science": "Computer Science",
    "accountancy": "Accountancy",
    "commerce": "Commerce",
    "hindi": "Hindi",
    "bengali": "Bengali",
}


def canonicalize_subject_name(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"[^A-Za-z &/]+", " ", str(raw)).strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in _CANONICAL_SUBJECTS:
        return _CANONICAL_SUBJECTS[low]
    for key, canon in _CANONICAL_SUBJECTS.items():
        if key in low:
            return canon
    return cleaned.title()


def _detect_board_from_doc(doc: NormalizedDocument) -> str | None:
    header_text = "\n".join(
        b.normalized_text for b in doc.blocks if b.block_type in {"document_header", "continuation_header"}
    )
    if not header_text:
        header_text = doc.raw_mmd[:1200]
    for board_name, pat in _BOARD_PATTERNS:
        if pat.search(header_text):
            return board_name
    return None


def _detect_sections_preview(question_doc: NormalizedDocument) -> list[dict[str, Any]]:
    previews: list[dict[str, Any]] = []
    for blk in question_doc.blocks:
        txt = (blk.normalized_text or "").strip()
        if not txt:
            continue
        m = _SECTION_HEADING_RE.match(txt)
        if not m and blk.block_type == "section_heading":
            previews.append(
                {
                    "raw_label": txt,
                    "section_id": txt.upper()[:16],
                    "marks_per_question_hint": None,
                    "page_number": blk.page_number,
                }
            )
            continue
        if m:
            sec_id = m.group(1).upper()
            tail = (m.group(2) or "").strip()
            mpq: float | None = None
            mm = _MARKS_EACH_RE.search(txt)
            if mm:
                val = mm.group(1) or mm.group(2)
                try:
                    mpq = float(val)
                except ValueError:
                    mpq = None
            previews.append(
                {
                    "raw_label": txt,
                    "section_id": sec_id,
                    "tail": tail,
                    "marks_per_question_hint": mpq,
                    "page_number": blk.page_number,
                }
            )
    return previews


def _detect_continuation_header_pages(answer_doc: NormalizedDocument) -> list[int]:
    pages: set[int] = set()
    for blk in answer_doc.blocks:
        if blk.page_number is None or blk.page_number <= 1:
            continue
        if blk.block_type == "continuation_header":
            pages.add(blk.page_number)
            continue
        low = (blk.normalized_text or "").lower()
        hits = sum(1 for tok in _CONTINUATION_HEADER_TOKENS if tok in low)
        if hits >= 2:
            pages.add(blk.page_number)
    return sorted(pages)


def _strip_style_macros(text: str) -> str:
    s = text or ""
    for _ in range(3):
        new_s = re.sub(r"\\(?:boldsymbol|mathbf|mathrm|mathit|text|operatorname)\s*\{([^{}]*)\}", r"\1", s)
        if new_s == s:
            break
        s = new_s
    return re.sub(r"\s+", " ", s)


def _detect_ocr_anomalies_count(
    question_doc: NormalizedDocument,
    answer_doc: NormalizedDocument,
    subject_canon: str | None,
) -> int:
    is_chem = (subject_canon or "").lower() == "chemistry"
    count = 0
    for doc in (question_doc, answer_doc):
        if not is_chem:
            count += len(_SMILES_RE.findall(doc.raw_mmd or ""))
        for blk in doc.blocks:
            txt = _strip_style_macros(blk.normalized_text or "")
            if re.search(r"(?:\\angle|prove\s+that|∠).{0,45}\bz\s*[a-z]\s*[=+\-]\s*z\s*[a-z]\b", txt, re.IGNORECASE):
                count += 1
    return count


def run_examination_preflight(
    *,
    question_doc: NormalizedDocument,
    answer_doc: NormalizedDocument,
    submission_id: str = "",
    subject_hint: str | None = None,
    board_hint: str | None = None,
    exam_title_hint: str | None = None,
) -> ExaminationPreflight:
    """Stage A0.5: Deterministic preflight over normalized question & answer documents."""
    q_meta = question_doc.metadata or {}
    a_meta = answer_doc.metadata or {}
    uncertainties: list[str] = []

    # 1. Subject resolution: question paper header ALWAYS takes precedence over missing/generic fallback!
    q_subj = canonicalize_subject_name(q_meta.get("subject_guess"))
    a_subj = canonicalize_subject_name(a_meta.get("subject_guess"))
    hint_subj = canonicalize_subject_name(subject_hint)

    if q_subj:
        subject_field = PreflightField(value=q_subj, source="question_paper_header", verified=True)
        if hint_subj and hint_subj.lower() != q_subj.lower():
            uncertainties.append(
                f"Submitted subject_hint '{hint_subj}' differs from question paper header '{q_subj}'; using question paper subject."
            )
    elif hint_subj:
        subject_field = PreflightField(value=hint_subj, source="submission_hint", verified=False)
    elif a_subj:
        subject_field = PreflightField(value=a_subj, source="answer_script_header", verified=False)
    else:
        subject_field = PreflightField(
            value=None,
            source="unknown",
            verified=False,
            uncertainty_reason="Subject not explicitly readable in question paper or submission metadata.",
        )
        uncertainties.append("Examination subject could not be determined from document headers.")

    # 2. Board resolution
    q_board = _detect_board_from_doc(question_doc)
    a_board = _detect_board_from_doc(answer_doc)
    if q_board:
        board_field = PreflightField(value=q_board, source="question_paper_header", verified=True)
    elif a_board:
        board_field = PreflightField(value=a_board, source="answer_script_header", verified=False)
    elif board_hint:
        board_field = PreflightField(value=str(board_hint).strip().upper(), source="submission_hint", verified=False)
    else:
        board_field = PreflightField(value=None, source="unknown", verified=False)

    # 3. Class level
    cls_val = q_meta.get("class_level") or a_meta.get("class_level")
    class_field = PreflightField(
        value=cls_val,
        source="question_paper_header" if q_meta.get("class_level") else ("answer_script_header" if a_meta.get("class_level") else "unknown"),
        verified=q_meta.get("class_level") is not None,
    )

    # 4. Exam title
    title_val = q_meta.get("exam_title") or exam_title_hint or a_meta.get("exam_title")
    title_field = PreflightField(
        value=title_val,
        source="question_paper_header" if q_meta.get("exam_title") else ("submission_hint" if exam_title_hint else "unknown"),
        verified=bool(q_meta.get("exam_title")),
    )

    # 5. Declared max marks
    dm_val = q_meta.get("declared_max_marks")
    if dm_val is None:
        dm_val = a_meta.get("declared_max_marks")
    marks_field = PreflightField(
        value=float(dm_val) if dm_val is not None else None,
        source="question_paper_header" if q_meta.get("declared_max_marks") is not None else ("answer_script_header" if a_meta.get("declared_max_marks") is not None else "unknown"),
        verified=q_meta.get("declared_max_marks") is not None,
    )

    # 6. Structural & modality characteristics
    sections_preview = _detect_sections_preview(question_doc)
    q_tables = sum(1 for b in question_doc.blocks if b.block_type == "table_row")
    q_diagrams = sum(
        1 for a in question_doc.image_assets if a.asset_role in {"question_diagram", "mcq_graphical_option"}
    )
    q_math_count = sum(len(b.math_expressions) for b in question_doc.blocks)
    a_math_count = sum(len(b.math_expressions) for b in answer_doc.blocks)
    total_math = q_math_count + a_math_count
    has_mcqs = bool(_MCQ_HINT_RE.search(question_doc.raw_mmd or "")) or bool(
        re.search(r"(?:\\item\[\([A-Da-d]\)\]|\([A-D]\)\s+)", question_doc.raw_mmd or "")
    )
    has_subquestions = bool(
        re.search(r"(?:\\item\[[IVXivx]+\.\]|\b(?:i|ii|iii|iv)\s*[.)])", question_doc.raw_mmd or "")
    )
    cont_header_pages = _detect_continuation_header_pages(answer_doc)
    ocr_anomalies = _detect_ocr_anomalies_count(question_doc, answer_doc, subject_field.value)

    low_conf_pages: list[int] = []
    ocr_warnings: list[str] = []
    for pd in answer_doc.page_dimensions:
        if pd.page_confidence is not None and pd.page_confidence < 0.72:
            low_conf_pages.append(pd.page_number)
            ocr_warnings.append(
                f"Answer page {pd.page_number} has low OCR confidence ({pd.page_confidence:.2f})."
            )
    for pd in question_doc.page_dimensions:
        if pd.page_confidence is not None and pd.page_confidence < 0.80:
            ocr_warnings.append(
                f"Question page {pd.page_number} has moderate/low OCR confidence ({pd.page_confidence:.2f})."
            )

    a_pages = answer_doc.page_count or len(answer_doc.page_dimensions)
    q_pages = question_doc.page_count or len(question_doc.page_dimensions)
    dense_handwriting = a_pages >= 4 or (total_math >= 20 and a_pages >= 2)

    chars = DocumentCharacteristics(
        has_sections=len(sections_preview) > 0,
        section_count_estimate=len(sections_preview),
        has_mcqs=has_mcqs,
        has_subquestions=has_subquestions,
        has_tables=q_tables > 0,
        has_diagrams=q_diagrams > 0,
        diagram_count=q_diagrams,
        has_mathematical_notation=total_math > 0 or (subject_field.value in {"Mathematics", "Physics", "Chemistry"}),
        math_expression_count=total_math,
        has_continuation_headers=len(cont_header_pages) > 0,
        continuation_header_pages=cont_header_pages,
        has_ocr_modality_anomalies=ocr_anomalies > 0,
        ocr_anomaly_count=ocr_anomalies,
        has_low_confidence_pages=len(low_conf_pages) > 0,
        low_confidence_pages=low_conf_pages,
        has_dense_multi_page_handwriting=dense_handwriting,
    )

    early_reasons: list[str] = []
    if chars.has_ocr_modality_anomalies:
        early_reasons.append(f"Detected {ocr_anomalies} unexpected OCR modality/symbol anomaly(ies).")
    if chars.has_continuation_headers:
        early_reasons.append(f"Repeated continuation-sheet header detected on answer pages {cont_header_pages}.")
    if chars.has_dense_multi_page_handwriting and chars.has_mathematical_notation:
        early_reasons.append("Dense multi-page handwritten mathematical working benefits from early page layout recovery before mapping.")
    if chars.has_low_confidence_pages and (chars.has_dense_multi_page_handwriting or len(low_conf_pages) >= 4):
        early_reasons.append(f"Low OCR confidence across {len(low_conf_pages)} answer pages ({low_conf_pages}).")

    requires_early = len(early_reasons) > 0
    strategy = (
        "multimodal_early_page_recovery_first"
        if requires_early
        else ("targeted_visual_verification" if (chars.has_diagrams or chars.has_mcqs) else "standard_deterministic")
    )

    return ExaminationPreflight(
        submission_id=submission_id,
        question_document_id=question_doc.document_id,
        answer_document_id=answer_doc.document_id,
        subject=subject_field,
        board=board_field,
        class_level=class_field,
        exam_title=title_field,
        declared_max_marks=marks_field,
        question_page_count=q_pages,
        answer_page_count=a_pages,
        detected_sections_preview=sections_preview,
        characteristics=chars,
        ocr_confidence_warnings=ocr_warnings,
        recommended_verification_strategy=strategy,
        requires_early_visual_recovery=requires_early,
        early_recovery_reasons=early_reasons,
        uncertainty_reasons=uncertainties,
    )
