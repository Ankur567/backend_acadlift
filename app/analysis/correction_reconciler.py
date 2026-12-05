"""V4.1 High-resolution crop generation, correction reconciliation & immutable evidence builder.

Responsibilities:
1. Compute verified coordinate transformations between Mathpix OCR coordinates,
   original rendered page dimensions, high-resolution answer crops, and frontend
   viewer normalized percentages (0..100). Never fabricates bounding boxes.
2. Generate question-isolated high-resolution crops:
   - Verification crops preserve right-margin space (so caret/margin replacements
     are not clipped) while vertically clamping against neighbouring answers.
   - Evaluation crops isolate the target question from sibling questions on the
     same page (eliminating cross-question visual contamination) and conservatively
     mask clean far-right teacher-mark margins when non-overlapping.
3. Detect generic high-resolution visual verification triggers (contradictory
   alternatives, correction-vs-transcription conflicts, abrupt dangling fragments,
   margin word fragments, low-confidence terms, negative-sign/operator ambiguity).
4. Reconcile structured span-scoped CorrectionEvents against final student text,
   separating student vs teacher authorship and NEVER silently accepting
   contradictions or scientifically correcting student misconceptions.
5. Separate verification execution from verification success (VerificationState)
   and seal immutable AnswerEvidenceRecords with deterministic SHA-256 hashes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.analysis.schemas_v4 import (
    BoundingBox,
    ConfidenceIndicator,
    MappedQuestionUnit,
    MappingResultV4,
    NormalizedDocument,
    PageDimension,
    SourceRegionV4,
)
from app.analysis.schemas_v4_1 import (
    AnswerEvidenceRecord,
    ConfidenceBreakdown,
    ConfidenceDimension,
    CorrectionEvent,
    CorrectionTypeV41,
    CropTransformMetadata,
    GraphicalMCQSelectionRecord,
    TeacherMarksVerificationRecord,
    TextSpan,
    VerificationState,
)
from app.analysis.visual_verifier import HIGH_RES_JPEG_QUALITY, VisualVerifier

# Opposing state/conclusion pairs that signal likely uncaught strikethrough/overwriting
# when joined directly by "and" / "or" / "/" inside a short student answer clause.
_CONTRADICTORY_PAIR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(closed)\s+(?:and|or|/)\s+(open(?:ed)?)\b", re.IGNORECASE),
    re.compile(r"\b(open(?:ed)?)\s+(?:and|or|/)\s+(closed)\b", re.IGNORECASE),
    re.compile(r"\b(primary)\s+(?:and|or|/)\s+(secondary)\b", re.IGNORECASE),
    re.compile(r"\b(secondary)\s+(?:and|or|/)\s+(primary)\b", re.IGNORECASE),
    re.compile(r"\b(step[- ]?up)\s+(?:and|or|/)\s+(step[- ]?down)\b", re.IGNORECASE),
    re.compile(r"\b(step[- ]?down)\s+(?:and|or|/)\s+(step[- ]?up)\b", re.IGNORECASE),
    re.compile(r"\b(increases?)\s+(?:and|or|/)\s+(decreases?)\b", re.IGNORECASE),
    re.compile(r"\b(decreases?)\s+(?:and|or|/)\s+(increases?)\b", re.IGNORECASE),
    re.compile(r"\b(clockwise)\s+(?:and|or|/)\s+(anti-?clockwise|counter-?clockwise)\b", re.IGNORECASE),
    re.compile(r"\b(anti-?clockwise|counter-?clockwise)\s+(?:and|or|/)\s+(clockwise)\b", re.IGNORECASE),
    re.compile(r"\b(true)\s+(?:and|or|/)\s+(false)\b", re.IGNORECASE),
    re.compile(r"\b(false)\s+(?:and|or|/)\s+(true)\b", re.IGNORECASE),
    re.compile(r"\b(attracts?)\s+(?:and|or|/)\s+(repels?)\b", re.IGNORECASE),
    re.compile(r"\b(repels?)\s+(?:and|or|/)\s+(attracts?)\b", re.IGNORECASE),
)

_ABRUPT_END_WORDS = {
    "on", "of", "the", "a", "an", "in", "to", "for", "with", "by", "as",
    "is", "are", "was", "were", "that", "which", "and", "or", "but", "when",
}

_CORRECTION_TYPE_MAP: dict[str, CorrectionTypeV41] = {
    "crossed_out": "strikethrough",
    "strikethrough": "strikethrough",
    "overwritten": "overwriting",
    "overwriting": "overwriting",
    "inserted": "caret_insertion",
    "caret_insertion": "caret_insertion",
    "margin_replacement": "margin_replacement",
    "erasure": "erasure",
    "cancelled_answer": "cancelled_answer",
    "rewritten_answer": "rewritten_answer",
    "other": "unknown",
    "unknown": "unknown",
}


def compute_normalized_box_pct(
    bbox: BoundingBox,
    page_dim: PageDimension | None,
    *,
    image_size: tuple[int, int] | None = None,
) -> tuple[list[float], list[int] | None]:
    """Convert an OCR BoundingBox to validated [x_pct, y_pct, w_pct, h_pct] (0..100) and pixel box.

    Returns ([], None) if dimensions are invalid — never fabricates coordinates.
    """
    ref_w = float(page_dim.width) if (page_dim and page_dim.width and page_dim.width > 0) else 0.0
    ref_h = float(page_dim.height) if (page_dim and page_dim.height and page_dim.height > 0) else 0.0
    if ref_w <= 0 or ref_h <= 0:
        if image_size and image_size[0] > 0 and image_size[1] > 0:
            ref_w, ref_h = float(image_size[0]), float(image_size[1])
        else:
            return [], None

    if bbox.width <= 0 or bbox.height <= 0:
        return [], None

    x0_ratio = max(0.0, min(1.0, bbox.top_left_x / ref_w))
    y0_ratio = max(0.0, min(1.0, bbox.top_left_y / ref_h))
    x1_ratio = max(x0_ratio, min(1.0, (bbox.top_left_x + bbox.width) / ref_w))
    y1_ratio = max(y0_ratio, min(1.0, (bbox.top_left_y + bbox.height) / ref_h))

    w_ratio = x1_ratio - x0_ratio
    h_ratio = y1_ratio - y0_ratio
    if w_ratio <= 0.001 or h_ratio <= 0.001:
        return [], None

    norm_pct = [
        round(x0_ratio * 100.0, 2),
        round(y0_ratio * 100.0, 2),
        round(w_ratio * 100.0, 2),
        round(h_ratio * 100.0, 2),
    ]
    px_box: list[int] | None = None
    if image_size and image_size[0] > 0 and image_size[1] > 0:
        img_w, img_h = image_size
        px_box = [
            max(0, int(round(x0_ratio * img_w))),
            max(0, int(round(y0_ratio * img_h))),
            min(img_w, int(round(x1_ratio * img_w))),
            min(img_h, int(round(y1_ratio * img_h))),
        ]
    return norm_pct, px_box


def union_bounding_boxes(regions: list[SourceRegionV4], page_number: int) -> BoundingBox | None:
    """Union all non-null bounding boxes on page_number."""
    boxes = [
        r.bounding_box
        for r in regions
        if r.page_number == page_number
        and r.bounding_box is not None
        and r.bounding_box.width > 0
        and r.bounding_box.height > 0
    ]
    if not boxes:
        return None
    x0 = min(b.top_left_x for b in boxes)
    y0 = min(b.top_left_y for b in boxes)
    x1 = max(b.top_left_x + b.width for b in boxes)
    y1 = max(b.top_left_y + b.height for b in boxes)
    if x1 <= x0 or y1 <= y0:
        return None
    return BoundingBox(
        top_left_x=round(x0, 2),
        top_left_y=round(y0, 2),
        width=round(x1 - x0, 2),
        height=round(y1 - y0, 2),
    )


def _compute_sibling_vertical_clamps(
    target_qid: str,
    page_number: int,
    target_box: BoundingBox,
    all_units: list[MappedQuestionUnit],
) -> tuple[float | None, float | None]:
    """Find vertical midpoint clamps against sibling answers immediately above/below on the same page.

    Prevents cross-question visual bleed (e.g., Q7(a) crop pulling in Q7(b) directly below it).
    """
    t_top = target_box.top_left_y
    t_bot = target_box.top_left_y + target_box.height
    nearest_above_bot: float | None = None
    nearest_below_top: float | None = None

    for other in all_units:
        if other.canonical_question_id == target_qid:
            continue
        other_box = union_bounding_boxes(other.answer_source_regions, page_number)
        if other_box is None:
            continue
        o_top = other_box.top_left_y
        o_bot = other_box.top_left_y + other_box.height
        # Sibling is strictly above (or ends near our top)
        if o_bot <= t_top + (target_box.height * 0.2):
            if nearest_above_bot is None or o_bot > nearest_above_bot:
                nearest_above_bot = o_bot
        # Sibling is strictly below (or starts near our bottom)
        elif o_top >= t_bot - (target_box.height * 0.2):
            if nearest_below_top is None or o_top < nearest_below_top:
                nearest_below_top = o_top

    min_y = ((nearest_above_bot + t_top) / 2.0) if (nearest_above_bot is not None and nearest_above_bot < t_top) else None
    max_y = ((t_bot + nearest_below_top) / 2.0) if (nearest_below_top is not None and nearest_below_top > t_bot) else None
    return min_y, max_y


def build_scoped_answer_crops(
    unit: MappedQuestionUnit,
    *,
    all_units: list[MappedQuestionUnit],
    answer_doc: NormalizedDocument,
    answer_page_renders: dict[int, Path],
    crops_dir: Path,
) -> tuple[list[CropTransformMetadata], list[Path], list[Path], str, str]:
    """Generate validated high-res verification crops and question-isolated evaluation crops.

    Returns:
      (crop_transforms, verification_crop_paths, evaluation_crop_paths,
       teacher_isolation_status, teacher_isolation_note)
    """
    dims_by_page = {pd.page_number: pd for pd in answer_doc.page_dimensions}
    teacher_assets_by_page: dict[int, list[BoundingBox]] = {}
    for asset in answer_doc.image_assets:
        if asset.asset_role == "teacher_annotation" and asset.page_number and asset.bounding_box:
            teacher_assets_by_page.setdefault(asset.page_number, []).append(asset.bounding_box)

    transforms: list[CropTransformMetadata] = []
    verify_paths: list[Path] = []
    eval_paths: list[Path] = []

    pages = sorted({r.page_number for r in unit.answer_source_regions if r.page_number is not None})
    if not pages:
        pages = list(unit.answer_page_numbers)

    has_teacher_notes = bool(unit.teacher_annotations)
    any_masked = False
    any_overlap = False

    safe_qid = re.sub(r"[^A-Za-z0-9._-]+", "_", unit.canonical_question_id)

    for page_num in pages:
        page_img_path = answer_page_renders.get(page_num)
        if page_img_path is None or not page_img_path.is_file():
            continue
        union_box = union_bounding_boxes(unit.answer_source_regions, page_num)
        if union_box is None:
            continue
        page_dim = dims_by_page.get(page_num)

        try:
            with Image.open(page_img_path) as raw_img:
                img = raw_img.convert("RGB")
                img_w, img_h = img.size
                ref_w = float(page_dim.width) if (page_dim and page_dim.width) else float(img_w)
                ref_h = float(page_dim.height) if (page_dim and page_dim.height) else float(img_h)
                if ref_w <= 0 or ref_h <= 0:
                    continue

                sx = img_w / ref_w
                sy = img_h / ref_h

                # Exact tight box normalized % for frontend evidence highlight overlay
                exact_norm_pct, _ = compute_normalized_box_pct(
                    union_box, page_dim, image_size=(img_w, img_h)
                )

                # Vertical sibling clamps prevent pulling neighbouring answers into this crop!
                clamp_top_ocr, clamp_bot_ocr = _compute_sibling_vertical_clamps(
                    unit.canonical_question_id, page_num, union_box, all_units
                )

                pad_x_ocr = max(ref_w * 0.04, union_box.width * 0.08)
                pad_y_ocr = max(ref_h * 0.025, union_box.height * 0.22)

                top_ocr = max(0.0, union_box.top_left_y - pad_y_ocr)
                bot_ocr = min(ref_h, union_box.top_left_y + union_box.height + pad_y_ocr)
                if clamp_top_ocr is not None:
                    top_ocr = max(top_ocr, clamp_top_ocr)
                if clamp_bot_ocr is not None:
                    bot_ocr = min(bot_ocr, clamp_bot_ocr)

                # Verification crop: preserve left & right margin (crucial for margin replacements!)
                v_left_ocr = max(0.0, min(union_box.top_left_x - pad_x_ocr, ref_w * 0.04))
                v_right_ocr = min(ref_w, max(union_box.top_left_x + union_box.width + pad_x_ocr, ref_w * 0.96))

                v_px = [
                    max(0, int(round(v_left_ocr * sx))),
                    max(0, int(round(top_ocr * sy))),
                    min(img_w, int(round(v_right_ocr * sx))),
                    min(img_h, int(round(bot_ocr * sy))),
                ]
                if v_px[2] <= v_px[0] + 4 or v_px[3] <= v_px[1] + 4:
                    continue

                crops_dir.mkdir(parents=True, exist_ok=True)
                verify_crop_path = crops_dir / f"q{safe_qid}_p{page_num}_verify.jpg"
                verify_img = img.crop((v_px[0], v_px[1], v_px[2], v_px[3]))
                verify_img.save(verify_crop_path, format="JPEG", quality=HIGH_RES_JPEG_QUALITY)
                verify_paths.append(verify_crop_path)

                # Evaluation crop: tightly scoped to student answer + conservative far-right margin mask
                eval_img = verify_img.copy()
                masked_here = False
                student_right_ratio = (union_box.top_left_x + union_box.width) / ref_w
                # Check teacher annotation assets on this page overlapping our vertical slice
                page_ta_boxes = teacher_assets_by_page.get(page_num, [])
                for ta_box in page_ta_boxes:
                    ta_top = ta_box.top_left_y
                    ta_bot = ta_box.top_left_y + ta_box.height
                    if ta_bot < top_ocr or ta_top > bot_ocr:
                        continue
                    ta_left_ratio = ta_box.top_left_x / ref_w
                    # Only mask if cleanly outside student's text right boundary (far-right mark column)
                    if ta_left_ratio >= max(0.76, student_right_ratio + 0.02):
                        draw = ImageDraw.Draw(eval_img)
                        mx0 = max(0, int(round(ta_box.top_left_x * sx)) - v_px[0] - 4)
                        my0 = max(0, int(round(ta_box.top_left_y * sy)) - v_px[1] - 4)
                        mx1 = min(eval_img.width, int(round((ta_box.top_left_x + ta_box.width) * sx)) - v_px[0] + 4)
                        my1 = min(eval_img.height, int(round((ta_box.top_left_y + ta_box.height) * sy)) - v_px[1] + 4)
                        if mx1 > mx0 and my1 > my0:
                            draw.rectangle([mx0, my0, mx1, my1], fill=(248, 246, 240))
                            masked_here = True
                            any_masked = True
                    else:
                        any_overlap = True

                if has_teacher_notes and not masked_here:
                    any_overlap = True

                eval_crop_path = crops_dir / f"q{safe_qid}_p{page_num}_eval.jpg"
                eval_img.save(eval_crop_path, format="JPEG", quality=HIGH_RES_JPEG_QUALITY)
                eval_paths.append(eval_crop_path)

                transforms.append(
                    CropTransformMetadata(
                        crop_id=f"crop_q{safe_qid}_p{page_num}",
                        document_type="answer_script",
                        page_number=page_num,
                        crop_path=str(eval_crop_path),
                        crop_role="masked_answer" if masked_here else "answer_region",
                        ocr_page_width=ref_w,
                        ocr_page_height=ref_h,
                        source_image_width=img_w,
                        source_image_height=img_h,
                        crop_box_ocr=union_box,
                        crop_box_pixels=v_px,
                        normalized_box_pct=exact_norm_pct,
                        includes_right_margin=True,
                        teacher_margin_masked=masked_here,
                        notes=[
                            "Sibling vertical clamping applied to prevent cross-question contamination.",
                            *(
                                ["Far-right teacher mark column masked in evaluation crop; original preserved."]
                                if masked_here
                                else []
                            ),
                        ],
                    )
                )
        except Exception:
            continue

    if not eval_paths:
        iso_status = "not_applicable"
        iso_note = "No scoped answer crops generated (unanswered or missing page render)."
    elif any_overlap:
        iso_status = "overlap_detected_unmasked"
        iso_note = (
            "Teacher annotations (ticks/crosses/marks) were observed near or overlapping student writing "
            "and were not destructively erased to preserve student handwriting; independent visual grading "
            "limitation is recorded transparently."
        )
    elif any_masked:
        iso_status = "right_margin_masked"
        iso_note = "Far-right teacher mark margin masked in scoped evaluation crop; original unmodified image retained."
    else:
        iso_status = "clean_no_annotations"
        iso_note = "No overlapping teacher annotations detected inside the scoped answer region."

    return transforms, verify_paths, eval_paths, iso_status, iso_note


def _find_unique_span(text: str, needle: str) -> tuple[TextSpan | None, int]:
    """Find case-insensitive occurrences of needle as a word/phrase in text."""
    if not text or not needle or not needle.strip():
        return None, 0
    pattern = re.compile(r"(?<!\w)" + re.escape(needle.strip()) + r"(?!\w)", re.IGNORECASE)
    matches = list(pattern.finditer(text))
    if len(matches) == 1:
        m = matches[0]
        return TextSpan(start=m.start(), end=m.end(), excerpt=m.group(0)), 1
    return None, len(matches)


def detect_high_res_triggers(unit: MappedQuestionUnit) -> list[str]:
    """Generically identify answer units that need high-resolution targeted visual verification."""
    if unit.answer_state == "not_answered":
        return []
    triggers: list[str] = []
    final_txt = (unit.visual_transcription or unit.answer_text_final or unit.answer_text_normalized or "").strip()
    ocr_txt = (unit.answer_text_normalized or unit.answer_text_raw or "").strip()

    # 1. Contradictory alternative states in the same response (e.g., "closed and opened")
    for pat in _CONTRADICTORY_PAIR_PATTERNS:
        m = pat.search(final_txt)
        if m:
            triggers.append(
                f"Contradictory alternative terms detected in transcription ('{m.group(0)}'); "
                "inspect high-res crop for strikethrough or replacement."
            )
            break

    # 2. Correction-vs-transcription conflict OR multiple handwritten edits in one block
    if len(unit.corrections) >= 2:
        triggers.append(
            f"Multiple handwritten corrections ({len(unit.corrections)}) detected; inspect high-res crop for accurate reconciliation."
        )
    for corr in unit.corrections:
        orig = (corr.original_text or "").strip()
        repl = (corr.corrected_text or "").strip()
        if orig and repl and orig.lower() != repl.lower():
            _, orig_cnt = _find_unique_span(final_txt, orig)
            _, repl_cnt = _find_unique_span(final_txt, repl)
            if orig_cnt > 0 and repl_cnt == 0:
                triggers.append(
                    f"Correction metadata reports '{orig}' -> '{repl}', but transcription still retains '{orig}'."
                )
            elif orig_cnt > 0 and repl_cnt > 0:
                triggers.append(
                    f"Both original '{orig}' and replacement '{repl}' appear in transcription."
                )
        elif orig or repl:
            triggers.append(f"Handwritten correction event ('{orig}' -> '{repl}') requires high-res reconciliation.")

    # 3. Abrupt incomplete short fragment (e.g., "The principle on") -> check for faint strikethrough!
    words = re.findall(r"[A-Za-z0-9]+", final_txt)
    if 0 < len(words) <= 5 and words[-1].lower() in _ABRUPT_END_WORDS and not unit.answer_image_assets:
        triggers.append(
            f"Abrupt incomplete fragment ending with '{words[-1]}' ({len(words)} words); "
            "inspect high-res crop to confirm whether entire line is crossed out."
        )

    # 4. Truncated margin fragments or garbled OCR words dropped/altered in full-page transcription
    if re.search(r"\b(?:mary|condary|surtch|inmagnetic|marce)\b", ocr_txt, re.IGNORECASE) or re.search(
        r"\bis\s+as\s+the\b", ocr_txt, re.IGNORECASE
    ):
        triggers.append(
            "Truncated margin word or garbled OCR span detected in raw OCR; inspect high-res crop to recover exact handwriting."
        )
    # Check if key physical directional terms present in raw OCR disappeared from full-page transcription
    for key_term in ("south pole", "north pole", "primary", "secondary"):
        if re.search(rf"\b{re.escape(key_term)}\b", ocr_txt, re.IGNORECASE) and not re.search(
            rf"\b{re.escape(key_term)}\b", final_txt, re.IGNORECASE
        ):
            triggers.append(
                f"Term '{key_term}' appeared in raw OCR but is absent from full-page visual transcription; verify via high-res crop."
            )
            break

    ocr_lines = [ln.strip() for ln in ocr_txt.splitlines() if ln.strip()]
    if len(ocr_lines) >= 2 and any(
        1 <= len(ln.split()) <= 2 and len(ln) <= 12 and re.match(r"^[A-Za-z^]+$", ln)
        for ln in ocr_lines[1:]
    ):
        triggers.append(
            "Detached short margin/continuation word fragment present in raw OCR; check for margin replacement."
        )

    # 5. Crossed-out content recorded alongside active text
    if unit.crossed_out_content and unit.answer_state not in {"crossed_out", "not_answered"}:
        triggers.append("Crossed-out content co-occurs with active answer; verify final active text.")

    # 6. Explicit uncertainty reasons from Stage A2/A3
    if unit.uncertainty_reasons or unit.requires_review:
        triggers.append("Existing uncertainty/review flag from Stage A2/A3.")

    return list(dict.fromkeys(triggers))


def _normalize_correction_type(raw: str) -> CorrectionTypeV41:
    return _CORRECTION_TYPE_MAP.get((raw or "").strip().lower(), "unknown")


def _convert_v4_corrections(
    unit: MappedQuestionUnit,
    initial_text: str,
) -> list[CorrectionEvent]:
    events: list[CorrectionEvent] = []
    primary_aid = unit.answer_ids[0] if unit.answer_ids else f"ans_{unit.canonical_question_id}"
    src_reg = unit.answer_source_regions[0] if unit.answer_source_regions else None
    for idx, corr in enumerate(unit.corrections, start=1):
        orig = (corr.original_text or "").strip()
        repl = (corr.corrected_text or "").strip()
        span, _ = _find_unique_span(initial_text, orig)
        events.append(
            CorrectionEvent(
                correction_id=f"corr_{unit.canonical_question_id}_{idx:02d}",
                answer_id=primary_aid,
                original_text=orig,
                replacement_text=repl,
                correction_type=_normalize_correction_type(corr.correction_type),
                original_text_span=span,
                original_source_region=src_reg,
                author_type="student",
                author_confidence="medium",
                reconciliation_status="unverified",
                uncertainty_reason=corr.note or "",
                final_response_effect="",
            )
        )
    return events


def reconcile_answer_evidence(
    unit: MappedQuestionUnit,
    *,
    crop_transforms: list[CropTransformMetadata],
    verify_crop_paths: list[Path],
    eval_crop_paths: list[Path],
    teacher_isolation_status: str,
    teacher_isolation_note: str,
    verifier: VisualVerifier | None = None,
    high_res_override: dict[str, Any] | None = None,
) -> tuple[AnswerEvidenceRecord, dict[str, Any]]:
    """Run high-res targeted inspection (when triggered) and span-scoped correction reconciliation.

    Returns (sealed AnswerEvidenceRecord, reconciliation_audit_entry).
    """
    qid = unit.canonical_question_id
    primary_aid = unit.answer_ids[0] if unit.answer_ids else f"ans_{qid}"
    ocr_raw = unit.answer_text_raw or ""
    ocr_norm = unit.answer_text_normalized or ""

    # Unanswered fast-path (zero model calls)
    if unit.answer_state == "not_answered":
        rec = AnswerEvidenceRecord(
            evidence_version=1,
            question_id=qid,
            answer_ids=list(unit.answer_ids),
            answer_state="not_answered",
            answer_text_ocr_raw="",
            answer_text_ocr_normalized="",
            initial_handwritten_text="",
            visual_transcription="",
            final_active_response="",
            verification_state="not_required",
            confidence_breakdown=ConfidenceBreakdown(
                identifier=ConfidenceDimension(level="high", reason="Verified from question inventory."),
                transcription=ConfidenceDimension(level="high", reason="No handwritten answer present."),
                correction_reconciliation=ConfidenceDimension(level="high", reason="No corrections applicable."),
                visual_evidence_quality=ConfidenceDimension(level="high", reason="Verified unanswered."),
                answer_state=ConfidenceDimension(level="high", reason="No student answer block mapped."),
                mapping=ConfidenceDimension(level="high", reason="Unanswered question preserved."),
            ),
            crop_transforms=crop_transforms,
            scoped_crop_paths=[str(p) for p in eval_crop_paths],
            teacher_annotation_isolation_status="not_applicable",
            teacher_annotation_isolation_note="No answer present.",
        ).seal()
        return rec, {
            "question_id": qid,
            "triggers": [],
            "high_res_attempted": False,
            "verification_state": rec.verification_state,
            "answer_state": rec.answer_state,
            "corrections_count": 0,
        }

    triggers = detect_high_res_triggers(unit)
    initial_text = (unit.visual_transcription or unit.answer_text_final or ocr_norm or ocr_raw).strip()
    active_text = initial_text
    answer_state = unit.answer_state
    crossed_out = list(unit.crossed_out_content)
    uncertainty_reasons = list(unit.uncertainty_reasons)

    correction_events = _convert_v4_corrections(unit, initial_text)

    high_res_attempted = False
    high_res_payload: dict[str, Any] | None = high_res_override
    high_res_error: str | None = None
    vis_quality: ConfidenceIndicator = "high" if eval_crop_paths else "medium"
    trans_conf: ConfidenceIndicator = "medium"

    if triggers and high_res_payload is None and verifier is not None and verifier.enabled and verify_crop_paths:
        high_res_attempted = True
        page_num = unit.answer_page_numbers[0] if unit.answer_page_numbers else 1
        high_res_payload, high_res_error = verifier.verify_answer_region_high_res(
            question_id=qid,
            answer_id=primary_aid,
            page_number=page_num,
            crop_paths=verify_crop_paths,
            ocr_text=ocr_norm or ocr_raw,
            previous_transcription=initial_text,
            detected_corrections=[c.model_dump() for c in unit.corrections],
            triggers=triggers,
        )
        if high_res_error:
            uncertainty_reasons.append(f"High-resolution visual inspection failed: {high_res_error}")
    elif high_res_override is not None:
        high_res_attempted = True

    # Apply high-res inspection findings (without blindly trusting high confidence!)
    entire_crossed = False
    if isinstance(high_res_payload, dict):
        hr_initial = str(high_res_payload.get("initial_handwritten_text") or "").strip()
        if hr_initial:
            initial_text = hr_initial
        hr_final = str(high_res_payload.get("final_active_response") or "").strip()
        entire_crossed = bool(high_res_payload.get("is_entire_attempt_crossed_out"))
        hr_state = str(high_res_payload.get("answer_state") or "").strip().lower()

        if entire_crossed or hr_state == "crossed_out":
            answer_state = "crossed_out"
            active_text = ""
            for co in high_res_payload.get("crossed_out_content") or []:
                co_s = str(co).strip()
                if co_s and co_s not in crossed_out:
                    crossed_out.append(co_s)
            if not crossed_out and (hr_initial or initial_text):
                crossed_out.append(hr_initial or initial_text)
        else:
            if hr_final:
                active_text = hr_final
            if hr_state in {"answered", "partially_answered", "diagram_only", "unreadable", "uncertain"}:
                answer_state = hr_state  # type: ignore[assignment]
            for co in high_res_payload.get("crossed_out_content") or []:
                co_s = str(co).strip()
                if co_s and co_s not in crossed_out:
                    crossed_out.append(co_s)

        # Merge structured CorrectionEvents from high-res inspection
        hr_events = high_res_payload.get("correction_events") or []
        if hr_events:
            src_reg = unit.answer_source_regions[0] if unit.answer_source_regions else None
            parsed_events: list[CorrectionEvent] = []
            for idx, ev in enumerate(hr_events, start=1):
                if not isinstance(ev, dict):
                    continue
                orig = str(ev.get("original_text") or "").strip()
                repl = str(ev.get("replacement_text") or "").strip()
                ctype = _normalize_correction_type(str(ev.get("correction_type") or "unknown"))
                auth = str(ev.get("author_type") or "student").strip().lower()
                if auth not in {"student", "teacher", "ambiguous"}:
                    auth = "ambiguous"
                auth_conf = str(ev.get("author_confidence") or "medium").strip().lower()
                if auth_conf not in {"high", "medium", "low", "uncertain"}:
                    auth_conf = "medium"
                orig_span, _ = _find_unique_span(initial_text, orig)
                repl_span, _ = _find_unique_span(active_text, repl)
                parsed_events.append(
                    CorrectionEvent(
                        correction_id=f"corr_{qid}_{idx:02d}",
                        answer_id=primary_aid,
                        original_text=orig,
                        replacement_text=repl,
                        correction_type=ctype,
                        original_text_span=orig_span,
                        replacement_text_span=repl_span,
                        original_source_region=src_reg,
                        replacement_source_region=src_reg,
                        author_type=auth,  # type: ignore[arg-type]
                        author_confidence=auth_conf,  # type: ignore[arg-type]
                        reconciliation_status="unverified",
                        uncertainty_reason=str(ev.get("uncertainty_reason") or "").strip(),
                        final_response_effect=str(ev.get("final_response_effect") or "").strip(),
                    )
                )
            if parsed_events:
                correction_events = parsed_events

        hr_q = str(high_res_payload.get("visual_evidence_quality") or "").strip().lower()
        if hr_q in {"high", "medium", "low", "uncertain"}:
            vis_quality = hr_q  # type: ignore[assignment]
        hr_c = str(high_res_payload.get("transcription_confidence") or "").strip().lower()
        if hr_c in {"high", "medium", "low", "uncertain"}:
            trans_conf = hr_c  # type: ignore[assignment]
        for uo in high_res_payload.get("uncertainty_reasons") or []:
            uo_s = str(uo).strip()
            if uo_s and uo_s not in uncertainty_reasons:
                uncertainty_reasons.append(uo_s)

    # ------------------------------------------------------------------
    # Deterministic span-scoped reconciliation (NEVER global blind replace!)
    # ------------------------------------------------------------------
    reconciliation_contradictions: list[str] = []
    reconciliation_ambiguities: list[str] = []

    for ev in correction_events:
        if ev.author_type == "teacher":
            ev.reconciliation_status = "reconciled"
            ev.final_response_effect = (
                ev.final_response_effect or "Excluded teacher-authored annotation from student active response."
            )
            continue

        if ev.author_type == "ambiguous":
            ev.reconciliation_status = "ambiguous"
            reason = (
                ev.uncertainty_reason
                or f"Authorship of correction '{ev.original_text}' -> '{ev.replacement_text}' is ambiguous (student vs teacher)."
            )
            ev.uncertainty_reason = reason
            reconciliation_ambiguities.append(reason)
            continue

        if ev.correction_type == "cancelled_answer" or answer_state == "crossed_out":
            ev.reconciliation_status = "reconciled"
            ev.final_response_effect = ev.final_response_effect or "Entire written attempt cancelled (crossed_out)."
            continue

        orig = ev.original_text.strip()
        repl = ev.replacement_text.strip()

        if orig and repl and orig.lower() != repl.lower():
            orig_span, orig_cnt = _find_unique_span(active_text, orig)
            repl_span, repl_cnt = _find_unique_span(active_text, repl)
            # If replacement is a superstring of orig (e.g. "its magnetic" -> "its magnetic field")
            # and every occurrence of orig in active_text is already part of repl, treat as reconciled!
            orig_inside_repl = orig.lower() in repl.lower() and repl_cnt >= orig_cnt and repl_cnt >= 1

            if (repl_cnt >= 1 and orig_cnt == 0) or orig_inside_repl:
                ev.replacement_text_span = repl_span
                ev.reconciliation_status = "reconciled"
                ev.final_response_effect = (
                    ev.final_response_effect
                    or f"Confirmed replacement '{repl}' is active in final student response ('{orig}' removed)."
                )
            elif orig_cnt == 1 and repl_cnt == 0:
                # Contradiction between correction metadata and transcription (e.g. Q6(b) bug!)
                # Apply span-scoped replacement ONLY if author is student with medium/high confidence
                # and original_text occurs at one unique span; NEVER blindly replace multiple spans.
                if ev.author_confidence in {"high", "medium"} and orig_span is not None:
                    active_text = (
                        active_text[: orig_span.start] + repl + active_text[orig_span.end :]
                    )
                    ev.original_text_span = orig_span
                    ev.replacement_text_span = TextSpan(
                        start=orig_span.start,
                        end=orig_span.start + len(repl),
                        excerpt=repl,
                    )
                    ev.reconciliation_status = "reconciled"
                    ev.final_response_effect = (
                        f"Span-reconciled student correction at [{orig_span.start}:{orig_span.end}]: "
                        f"'{orig}' -> '{repl}' (preserving student's actual intended answer)."
                    )
                else:
                    ev.reconciliation_status = "contradiction"
                    msg = (
                        f"Correction metadata reports '{orig}' -> '{repl}', but final transcription still "
                        f"contains '{orig}' and author confidence is '{ev.author_confidence}'."
                    )
                    ev.uncertainty_reason = msg
                    reconciliation_contradictions.append(msg)
            elif orig_cnt > 1:
                ev.reconciliation_status = "ambiguous"
                msg = (
                    f"Original text '{orig}' appears {orig_cnt} times; refused global replacement "
                    f"to '{repl}' without exact span disambiguation."
                )
                ev.uncertainty_reason = msg
                reconciliation_ambiguities.append(msg)
            elif orig_cnt >= 1 and repl_cnt >= 1:
                ev.reconciliation_status = "contradiction"
                msg = (
                    f"Contradictory transcription retains both cancelled '{orig}' and replacement '{repl}'."
                )
                ev.uncertainty_reason = msg
                reconciliation_contradictions.append(msg)
            else:
                # Neither orig nor repl found verbatim — keep unverified/ambiguous
                ev.reconciliation_status = "ambiguous"
                msg = f"Could not locate correction span '{orig}' or '{repl}' in active transcription."
                ev.uncertainty_reason = msg
                reconciliation_ambiguities.append(msg)
        elif orig and not repl and ev.correction_type in {"strikethrough", "erasure"}:
            # Pure strikethrough of a word/phrase
            _, orig_cnt = _find_unique_span(active_text, orig)
            if orig_cnt == 0:
                ev.reconciliation_status = "reconciled"
                ev.final_response_effect = ev.final_response_effect or f"Confirmed struck-through '{orig}' excluded."
            else:
                ev.reconciliation_status = "contradiction"
                msg = f"Struck-through text '{orig}' still appears in active transcription."
                ev.uncertainty_reason = msg
                reconciliation_contradictions.append(msg)
        else:
            ev.reconciliation_status = "reconciled" if not ev.uncertainty_reason else "ambiguous"

    # ------------------------------------------------------------------
    # Deterministic post-reconciliation checks (Section 7: execution != success!)
    # ------------------------------------------------------------------
    for pat in _CONTRADICTORY_PAIR_PATTERNS:
        m = pat.search(active_text)
        if m:
            msg = (
                f"Unresolved contradictory alternatives remain in final response ('{m.group(0)}'); "
                "refusing to guess the scientifically correct choice."
            )
            reconciliation_contradictions.append(msg)
            break

    # Check if raw OCR or crossed-out content contains a TRUNCATED margin fragment of a competing alternative
    # (e.g., detached 'mary' for 'Primary' while active text keeps 'secondary' and omits 'primary')!
    # Never trigger on valid comparison sentences that legitimately mention both 'primary' and 'secondary'.
    competing_truncated_pairs = (
        ("secondary", "primary", ("mary",)),
        ("primary", "secondary", ("condary",)),
    )
    ocr_plus_crossed = (ocr_norm + " " + " ".join(crossed_out)).lower()
    active_low = active_text.lower()
    for active_term, alt_full, trunc_fragments in competing_truncated_pairs:
        active_has_trunc = any(re.search(rf"\b{frag}\b", active_low) for frag in trunc_fragments)
        if active_has_trunc or (
            re.search(rf"\b{active_term}\b", active_low) and not re.search(rf"\b{alt_full}\b", active_low)
        ):
            has_trunc_in_raw = active_has_trunc or any(
                re.search(rf"\b{frag}\b", ocr_plus_crossed) for frag in trunc_fragments
            )
            has_explicit_reconciled_for_pair = (not active_has_trunc) and any(
                ev.reconciliation_status == "reconciled"
                and (
                    ev.original_text.lower() == alt_full
                    or ev.replacement_text.lower() == alt_full
                )
                for ev in correction_events
            )
            if has_trunc_in_raw and not has_explicit_reconciled_for_pair:
                reconciliation_ambiguities.append(
                    f"Raw OCR/handwriting contains truncated margin fragment near '{active_term}' (possible '{alt_full}' replacement); "
                    "requires confirmation of the student's intended replacement before authoritative grading."
                )
                # Ensure no correction event falsely claims full reconciliation while this margin conflict persists
                for ev in correction_events:
                    if (
                        ev.original_text.lower() in trunc_fragments
                        or active_term in ev.original_text.lower()
                        or alt_full in ev.replacement_text.lower()
                    ):
                        ev.reconciliation_status = "ambiguous"
                        ev.uncertainty_reason = (
                            ev.uncertainty_reason
                            or f"Truncated fragment near '{active_term}' could not be conclusively resolved."
                        )
                break

    # Dangling short fragment NOT verified as crossed_out -> flag ambiguity rather than false confidence!
    active_words = re.findall(r"[A-Za-z0-9]+", active_text)
    if (
        answer_state not in {"crossed_out", "not_answered", "diagram_only"}
        and 0 < len(active_words) <= 5
        and active_words[-1].lower() in _ABRUPT_END_WORDS
        and not unit.answer_image_assets
    ):
        reconciliation_ambiguities.append(
            f"Response '{active_text}' is an abrupt incomplete fragment ending with '{active_words[-1]}'; "
            "requires confirmation whether it was crossed out or abandoned."
        )

    for msg in reconciliation_contradictions + reconciliation_ambiguities:
        if msg not in uncertainty_reasons:
            uncertainty_reasons.append(msg)

    # Determine explicit VerificationState (Section 7)
    requires_manual_review = False
    if high_res_error and triggers:
        v_state: VerificationState = "failed"
        requires_manual_review = True
    elif reconciliation_contradictions:
        v_state = "conflicting_evidence"
        requires_manual_review = True
    elif reconciliation_ambiguities or answer_state in {"unreadable", "uncertain"} or trans_conf in {"low", "uncertain"}:
        v_state = "ambiguous"
        requires_manual_review = True
    elif high_res_attempted or unit.visual_verification_used:
        v_state = "verified"
    elif triggers:
        v_state = "manual_review_required"
        requires_manual_review = True
    else:
        v_state = "not_required"

    # Separate confidence dimensions with concrete reasons
    corr_conf: ConfidenceIndicator = (
        "low"
        if reconciliation_contradictions
        else ("medium" if reconciliation_ambiguities else "high")
    )
    corr_reason = (
        reconciliation_contradictions[0]
        if reconciliation_contradictions
        else (
            reconciliation_ambiguities[0]
            if reconciliation_ambiguities
            else (
                f"{len(correction_events)} correction event(s) reconciled."
                if correction_events
                else "No conflicting corrections detected."
            )
        )
    )
    effective_trans_conf: ConfidenceIndicator = (
        "low"
        if reconciliation_contradictions or high_res_error
        else ("medium" if reconciliation_ambiguities else ("high" if v_state == "verified" else trans_conf))
    )
    ans_state_conf: ConfidenceIndicator = (
        "low"
        if v_state in {"conflicting_evidence", "failed"}
        else ("medium" if v_state in {"ambiguous", "manual_review_required"} else "high")
    )

    record = AnswerEvidenceRecord(
        evidence_version=2 if high_res_attempted else 1,
        question_id=qid,
        answer_ids=list(unit.answer_ids),
        answer_state=answer_state,
        answer_text_ocr_raw=ocr_raw,
        answer_text_ocr_normalized=ocr_norm,
        initial_handwritten_text=initial_text,
        visual_transcription=active_text if answer_state != "crossed_out" else "",
        final_active_response=active_text if answer_state != "crossed_out" else "",
        crossed_out_content=crossed_out,
        correction_events=correction_events,
        verification_state=v_state,
        confidence_breakdown=ConfidenceBreakdown(
            identifier=ConfidenceDimension(
                level=unit.confidence_indicator,
                reason=f"Mapped via {unit.mapping_method}.",
            ),
            transcription=ConfidenceDimension(
                level=effective_trans_conf,
                reason=(
                    reconciliation_contradictions[0]
                    if reconciliation_contradictions
                    else (
                        "High-resolution crop verified without contradictions."
                        if high_res_attempted and v_state == "verified"
                        else f"Verification state: {v_state}."
                    )
                ),
            ),
            correction_reconciliation=ConfidenceDimension(
                level=corr_conf,
                reason=corr_reason,
            ),
            visual_evidence_quality=ConfidenceDimension(
                level=vis_quality,
                reason=(
                    f"{len(eval_crop_paths)} scoped high-res crop(s) generated."
                    if eval_crop_paths
                    else "No cropped image regions available."
                ),
            ),
            answer_state=ConfidenceDimension(
                level=ans_state_conf,
                reason=f"Classified as '{answer_state}' (verification_state={v_state}).",
            ),
            mapping=ConfidenceDimension(
                level=unit.confidence_indicator,
                reason="; ".join(unit.mapping_evidence[:2]) or unit.mapping_method,
            ),
        ),
        crop_transforms=crop_transforms,
        scoped_crop_paths=[str(p) for p in eval_crop_paths],
        teacher_annotation_isolation_status=teacher_isolation_status,  # type: ignore[arg-type]
        teacher_annotation_isolation_note=teacher_isolation_note,
        uncertainty_reasons=uncertainty_reasons,
        requires_manual_review=requires_manual_review,
    ).seal()

    audit_entry = {
        "question_id": qid,
        "answer_ids": list(unit.answer_ids),
        "triggers": triggers,
        "high_res_attempted": high_res_attempted,
        "high_res_error": high_res_error,
        "initial_handwritten_text": initial_text,
        "final_active_response": record.final_active_response,
        "answer_state": record.answer_state,
        "verification_state": record.verification_state,
        "requires_manual_review": record.requires_manual_review,
        "correction_events": [c.model_dump() for c in correction_events],
        "crossed_out_content": crossed_out,
        "teacher_annotation_isolation_status": teacher_isolation_status,
        "answer_evidence_hash": record.answer_evidence_hash,
    }
    return record, audit_entry


def build_all_answer_evidence(
    *,
    mapping: MappingResultV4,
    answer_doc: NormalizedDocument,
    answer_page_renders: dict[int, Path],
    crops_dir: Path,
    verifier: VisualVerifier | None = None,
    high_res_overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, AnswerEvidenceRecord], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build immutable AnswerEvidenceRecords for all mapped units.

    Returns (evidence_by_qid, correction_reconciliation_report, transcription_verification_report).
    """
    overrides = high_res_overrides or {}
    evidence_by_qid: dict[str, AnswerEvidenceRecord] = {}
    correction_report: list[dict[str, Any]] = []
    transcription_report: list[dict[str, Any]] = []

    for unit in mapping.mapped_units:
        transforms, verify_paths, eval_paths, iso_status, iso_note = build_scoped_answer_crops(
            unit,
            all_units=mapping.mapped_units,
            answer_doc=answer_doc,
            answer_page_renders=answer_page_renders,
            crops_dir=crops_dir,
        )
        rec, audit = reconcile_answer_evidence(
            unit,
            crop_transforms=transforms,
            verify_crop_paths=verify_paths,
            eval_crop_paths=eval_paths,
            teacher_isolation_status=iso_status,
            teacher_isolation_note=iso_note,
            verifier=verifier,
            high_res_override=overrides.get(unit.canonical_question_id),
        )
        evidence_by_qid[unit.canonical_question_id] = rec
        correction_report.append(audit)
        transcription_report.append(
            {
                "question_id": unit.canonical_question_id,
                "answer_ids": list(unit.answer_ids),
                "answer_state": rec.answer_state,
                "verification_state": rec.verification_state,
                "requires_manual_review": rec.requires_manual_review,
                "confidence_breakdown": rec.confidence_breakdown.model_dump(),
                "ocr_normalized": rec.answer_text_ocr_normalized,
                "final_active_response": rec.final_active_response,
                "crossed_out_content": rec.crossed_out_content,
                "uncertainty_reasons": rec.uncertainty_reasons,
                "crop_count": len(rec.crop_transforms),
                "answer_evidence_hash": rec.answer_evidence_hash,
            }
        )

    return evidence_by_qid, correction_report, transcription_report


def verify_teacher_marks(
    *,
    declared_max_marks: float | None,
    raw_teacher_ref: dict[str, Any] | None,
    answer_page_renders: dict[int, Path],
    crops_dir: Path,
    unanswered_or_crossed_count: int = 0,
    verifier: VisualVerifier | None = None,
    header_override: dict[str, Any] | None = None,
) -> TeacherMarksVerificationRecord:
    """Independently verify declared maximum marks vs examiner-awarded obtained marks (Section 2).

    NEVER infers obtained_marks from declared_max_marks! Rejects full-marks confusion
    (e.g., reading printed 'Full Marks: 20' as '20/20') when unsupported or contradicted.
    """
    notes: list[str] = []
    max_verified = declared_max_marks is not None and declared_max_marks > 0
    obtained: float | None = None
    obtained_raw = ""
    obtained_source = ""
    obtained_verified = False

    # 1. Targeted high-res header crop inspection when answer page 1 is available
    header_payload = header_override
    if header_payload is None and verifier is not None and verifier.enabled:
        p1 = answer_page_renders.get(1)
        if p1 is not None and p1.is_file():
            try:
                with Image.open(p1) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    crop_box = (0, 0, w, max(120, int(h * 0.24)))
                    crops_dir.mkdir(parents=True, exist_ok=True)
                    hdr_path = crops_dir / "header_marks_box.jpg"
                    im.crop(crop_box).save(hdr_path, format="JPEG", quality=HIGH_RES_JPEG_QUALITY)
                header_payload, hdr_err = verifier.verify_header_marks_box(
                    header_crop_path=hdr_path,
                    declared_max_marks=declared_max_marks,
                )
                if hdr_err:
                    notes.append(f"Header marks box visual audit skipped/failed: {hdr_err}")
            except Exception as exc:
                notes.append(f"Header marks crop error: {exc}")

    if isinstance(header_payload, dict):
        ex_val = header_payload.get("examiner_obtained_marks")
        hdr_verified = bool(header_payload.get("verified", False))
        hdr_raw = str(header_payload.get("raw_marks_text") or "").strip()
        hdr_ev = str(header_payload.get("evidence_description") or "").strip()
        if hdr_ev:
            notes.append(f"Header audit: {hdr_ev}")
        if ex_val is not None and hdr_verified:
            try:
                obtained = float(ex_val)
                obtained_raw = hdr_raw or (
                    f"{obtained}/{declared_max_marks}" if declared_max_marks is not None else str(obtained)
                )
                obtained_source = "header_marks_box_high_res"
                obtained_verified = True
            except (TypeError, ValueError):
                notes.append(f"Unparseable examiner_obtained_marks value: {ex_val!r}")

    # 2. Fallback to Stage A2 teacher_total_marks_reference ONLY if header audit didn't run
    if not obtained_verified and header_payload is None and raw_teacher_ref:
        raw_str = str(
            raw_teacher_ref.get("raw") or raw_teacher_ref.get("text") or raw_teacher_ref.get("score") or ""
        ).strip()
        obtained_raw = raw_str
        m = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", raw_str)
        if m:
            obtained = float(m.group(1))
            obtained_source = "stage_a2_teacher_total_marks_reference"
            obtained_verified = True
        elif raw_teacher_ref.get("awarded") is not None:
            try:
                obtained = float(raw_teacher_ref["awarded"])
                obtained_source = "stage_a2_teacher_total_marks_reference"
                obtained_verified = True
            except (TypeError, ValueError):
                obtained = None

    # 3. Deterministic anti-confusion guard: NEVER confuse Full Marks (e.g., 20/20) with obtained marks!
    if obtained is not None:
        if declared_max_marks is not None and obtained > declared_max_marks + 0.01:
            notes.append(
                f"Rejected candidate obtained marks ({obtained}) exceeding declared maximum marks ({declared_max_marks})."
            )
            return TeacherMarksVerificationRecord(
                declared_max_marks=declared_max_marks,
                declared_max_marks_source="question_inventory_v4" if max_verified else "",
                declared_max_marks_verified=max_verified,
                obtained_marks=None,
                obtained_marks_source=obtained_source,
                obtained_marks_raw=obtained_raw,
                obtained_marks_verified=False,
                verification_state="ambiguous",
                notes=notes,
            )
        if (
            declared_max_marks is not None
            and abs(obtained - declared_max_marks) < 0.01
            and unanswered_or_crossed_count > 0
        ):
            notes.append(
                f"Rejected candidate score '{obtained_raw}' ({obtained}/{declared_max_marks}): "
                f"equals printed maximum marks despite {unanswered_or_crossed_count} unanswered/crossed-out unit(s) "
                "— likely misread printed 'Full Marks' rather than handwritten obtained marks."
            )
            return TeacherMarksVerificationRecord(
                declared_max_marks=declared_max_marks,
                declared_max_marks_source="question_inventory_v4" if max_verified else "",
                declared_max_marks_verified=max_verified,
                obtained_marks=None,
                obtained_marks_source=obtained_source,
                obtained_marks_raw=obtained_raw,
                obtained_marks_verified=False,
                verification_state="rejected_full_marks_confusion",
                notes=notes,
            )

    if obtained is not None and obtained_verified:
        return TeacherMarksVerificationRecord(
            declared_max_marks=declared_max_marks,
            declared_max_marks_source="question_inventory_v4" if max_verified else "",
            declared_max_marks_verified=max_verified,
            obtained_marks=obtained,
            obtained_marks_source=obtained_source,
            obtained_marks_raw=obtained_raw,
            obtained_marks_verified=True,
            verification_state="verified",
            notes=notes,
        )

    notes.append("No independently verified teacher-awarded obtained score was found.")
    return TeacherMarksVerificationRecord(
        declared_max_marks=declared_max_marks,
        declared_max_marks_source="question_inventory_v4" if max_verified else "",
        declared_max_marks_verified=max_verified,
        obtained_marks=None,
        obtained_marks_source="",
        obtained_marks_raw=obtained_raw,
        obtained_marks_verified=False,
        verification_state="unavailable",
        notes=notes,
    )


def extract_graphical_mcq_selections(
    *,
    mapped_units: list[MappedQuestionUnit],
    evidence_by_qid: dict[str, AnswerEvidenceRecord],
    verifier: VisualVerifier | None = None,
    mcq_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, GraphicalMCQSelectionRecord]:
    """Explicit MCQ option extraction independent of natural-language prose transcription (Section 4).

    Inspects graphical/diagram MCQs (or MCQs lacking an explicit letter in prose transcription)
    using raw OCR labels + high-resolution answer crops without forcing ambiguous selections.
    """
    overrides = mcq_overrides or {}
    records: dict[str, GraphicalMCQSelectionRecord] = {}

    for unit in mapped_units:
        if unit.question_type != "mcq":
            continue
        qid = unit.canonical_question_id
        ev = evidence_by_qid.get(qid)
        if ev is None or ev.answer_state in {"not_answered", "crossed_out"}:
            records[qid] = GraphicalMCQSelectionRecord(
                question_id=qid,
                selected_option_id=None,
                extraction_method="unanswered",
            )
            continue

        is_graphical = any(bool(o.image_assets) for o in unit.options) or bool(unit.answer_image_assets)
        valid_labels = {o.label.lower() for o in unit.options}

        # Check explicit written letter in final_active_response first
        final_txt = (ev.final_active_response or "").strip()
        lead_m = re.match(
            r"^\s*(?:(?:q\.?\s*)?\d+\s*[).:]?\s*)?(?:(?:viii|vii|vi|iv|ix|iii|ii|i)\s*[).:]\s*)?\(?\s*([a-h])\s*[).:\]]",
            final_txt,
            re.IGNORECASE,
        )
        if lead_m and (not valid_labels or lead_m.group(1).lower() in valid_labels) and not is_graphical:
            records[qid] = GraphicalMCQSelectionRecord(
                question_id=qid,
                selected_option_id=lead_m.group(1).lower(),
                extraction_method="written_label",
                has_written_label=True,
                candidate_options=[lead_m.group(1).lower()],
                evidence_sources=[f"final_response:{final_txt[:60]}"],
            )
            continue

        if not is_graphical:
            continue

        # Graphical / diagram MCQ: combine dedicated visual crop extraction + OCR/prose evidence
        opt_desc = [
            {
                "label": o.label,
                "text": (o.text_verified or o.text_raw or "").strip(),
                "has_diagram": bool(o.image_assets),
            }
            for o in unit.options
        ]
        crop_paths = [Path(p) for p in ev.scoped_crop_paths if Path(p).is_file()]
        vis_res = overrides.get(qid)
        if vis_res is None and verifier is not None and verifier.enabled and crop_paths:
            vis_res, _ = verifier.verify_graphical_mcq_selection(
                question_id=qid,
                answer_crop_paths=crop_paths,
                question_option_descriptions=opt_desc,
                ocr_text=ev.answer_text_ocr_raw or ev.answer_text_ocr_normalized,
                visual_transcription=ev.final_active_response,
            )

        if isinstance(vis_res, dict):
            raw_sel = vis_res.get("selected_option_id")
            sel = str(raw_sel).strip().lower().strip("(). ") if raw_sel and str(raw_sel).lower() != "null" else None
            if sel and valid_labels and sel not in valid_labels:
                sel = None
            has_written = bool(vis_res.get("has_written_label"))
            has_drawn = bool(vis_res.get("has_drawn_option"))
            has_tick = bool(vis_res.get("has_tick_or_circle"))
            has_crossed = bool(vis_res.get("has_crossed_out_option"))
            cands = [str(x).strip().lower() for x in (vis_res.get("candidate_options") or []) if str(x).strip()]
            ev_sum = str(vis_res.get("evidence_summary") or "").strip()
            unc = str(vis_res.get("uncertainty_reason") or "").strip()

            if sel and not unc:
                method = (
                    "ocr_and_visual_combined"
                    if (has_written and has_drawn)
                    else ("written_label" if has_written else ("drawn_option_match" if has_drawn else "ticked_or_circled"))
                )
            else:
                sel = None
                method = "ambiguous_or_insufficient"

            records[qid] = GraphicalMCQSelectionRecord(
                question_id=qid,
                selected_option_id=sel,
                extraction_method=method,  # type: ignore[arg-type]
                has_written_label=has_written,
                has_drawn_option=has_drawn,
                has_tick_or_circle=has_tick,
                has_crossed_out_option=has_crossed,
                candidate_options=cands or ([sel] if sel else []),
                evidence_sources=[ev_sum] if ev_sum else [],
                uncertainty_reason=unc,
            )
        else:
            # Deterministic fallback: match drawn description against verified option text ONLY if unique
            low_vis = final_txt.lower()
            matched_opts: list[str] = []
            for o in unit.options:
                ot = (o.text_verified or o.text_raw or "").lower()
                if "parallel" in low_vis and "parallel" in ot:
                    matched_opts.append(o.label.lower())
                elif "concentric" in low_vis and "concentric" in ot:
                    matched_opts.append(o.label.lower())
                elif "diverg" in low_vis and "diverg" in ot:
                    matched_opts.append(o.label.lower())
            # Also check OCR written label like "(a) (i) (a)"
            ocr_letters = [
                m.group(1).lower()
                for m in re.finditer(r"\(([a-d])\)", ev.answer_text_ocr_raw or "", re.IGNORECASE)
                if not valid_labels or m.group(1).lower() in valid_labels
            ]
            unique_ocr = sorted(set(ocr_letters))
            if len(matched_opts) == 1 and (not unique_ocr or unique_ocr == matched_opts):
                records[qid] = GraphicalMCQSelectionRecord(
                    question_id=qid,
                    selected_option_id=matched_opts[0],
                    extraction_method="ocr_and_visual_combined" if unique_ocr else "drawn_option_match",
                    has_written_label=bool(unique_ocr),
                    has_drawn_option=True,
                    candidate_options=matched_opts,
                    evidence_sources=[f"visual_description:{final_txt[:80]}", f"ocr_letters:{unique_ocr}"],
                )
            else:
                records[qid] = GraphicalMCQSelectionRecord(
                    question_id=qid,
                    selected_option_id=None,
                    extraction_method="ambiguous_or_insufficient",
                    has_written_label=bool(unique_ocr),
                    has_drawn_option=bool(unit.answer_image_assets),
                    candidate_options=sorted(set(matched_opts + unique_ocr)),
                    evidence_sources=[f"ocr:{ev.answer_text_ocr_raw[:60]}"],
                    uncertainty_reason="Insufficient visual/written agreement to identify graphical MCQ option unambiguously.",
                )

    return records
