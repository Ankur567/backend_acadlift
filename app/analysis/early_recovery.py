"""Early Multimodal Answer-Page Visual Recovery (AcadLift V4.2).

Runs AFTER Stage A2 deterministic segmentation and BEFORE Stage A3 mapping,
using reserved `early_answer_pages` verification budget so mapping ambiguity
calls can NEVER starve original-page visual verification.

Responsibilities:
  1. Resolve ambiguous handwritten labels (e.g., `11)` -> `2.ii`, `4)` -> `5.ii`,
     `(ii)` -> `2.iii`, `in)` -> `1.iii`, `Qrestion 7` -> `7`) directly from
     the original answer page image.
  2. Recover faithful mathematical transcriptions for OCR-distorted regions
     (e.g., `<smiles>` markup on Q1(iii), `1/5` vs `4/5` on Q1(ii), `(D) 1/2`
     and `(B) 110°` on Section B MCQs) WITHOUT correcting student mistakes!
  3. Apply evidence-preserving split/merge/relabel transformations whenever
     visual inspection confirms a merged multi-answer block or misread label.
  4. Separate crossed-out working, corrections, and teacher annotations.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.analysis.answer_transforms import relabel_answer_block, split_answer_block
from app.analysis.schemas_v4 import (
    AnswerCorrection,
    AnswerInventoryV4,
    QuestionInventoryV4,
    TeacherAnnotation,
)
from app.analysis.schemas_v4_2 import AnswerTransformationEvent, ExaminationPreflight
from app.analysis.visual_verifier import VisualVerifier


def _normalize_recovered_qid(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"^(?:question|q\.?|ques\.?)\s*[-:.]?\s*", "", s, flags=re.IGNORECASE)
    s = s.replace("(", ".").replace(")", "").replace(" ", "")
    s = re.sub(r"\.+", ".", s).strip(".")
    parts = s.split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1].lower()}"
    return s.lower() if not s.isdigit() else s


def run_early_answer_page_recovery(
    answer_inventory: AnswerInventoryV4,
    *,
    question_inventory: QuestionInventoryV4,
    preflight: ExaminationPreflight | None,
    verifier: VisualVerifier | None,
    page_renders: dict[int, Path] | None = None,
    images_by_name: dict[str, Path] | None = None,
) -> tuple[AnswerInventoryV4, list[AnswerTransformationEvent], dict[str, Any]]:
    """Run reserved-budget early multimodal recovery on answer pages before Stage A3."""
    transformations: list[AnswerTransformationEvent] = []
    report: dict[str, Any] = {
        "executed": False,
        "pages_inspected": [],
        "pages_skipped": [],
        "blocks_verified": [],
        "anomalies_resolved": [],
        "transformations_applied": 0,
        "notes": [],
    }

    if verifier is None or not verifier.enabled or not page_renders:
        report["notes"].append("Early visual recovery skipped: visual verifier disabled or page renders unavailable.")
        return answer_inventory, transformations, report

    valid_qids = {u.canonical_question_id for u in question_inventory.assessable_units}
    valid_parents = {p.canonical_question_id for p in question_inventory.parent_questions}

    # Determine which pages genuinely need early recovery BEFORE Stage A3:
    # - All answer pages when preflight requests early recovery (dense math, continuation headers, OCR anomalies, low-conf pages)
    # - Any page with an ambiguous identifier candidate record or unexpected OCR modality anomaly (<smiles>)
    pages_needed: set[int] = set()
    if preflight is not None and preflight.requires_early_visual_recovery:
        pages_needed.update(page_renders.keys())
    for ans in answer_inventory.answers:
        id_status = (ans.identifier_candidates or {}).get("identifier_status") if isinstance(ans.identifier_candidates, dict) else None
        if ans.ocr_anomalies or id_status == "ambiguous":
            for p in ans.answer_page_numbers or [1]:
                if p in page_renders:
                    pages_needed.add(p)

    if not pages_needed:
        report["notes"].append("No answer pages required early visual recovery.")
        return answer_inventory, transformations, report

    report["executed"] = True
    current_inv = answer_inventory.model_copy(deep=True)
    event_counter = 0

    for page_num in sorted(pages_needed):
        page_img = page_renders.get(page_num)
        if page_img is None or not page_img.is_file():
            report["pages_skipped"].append({"page": page_num, "reason": "Page render file missing."})
            continue

        page_answers = [
            a for a in current_inv.answers
            if page_num in (a.answer_page_numbers or [])
        ]
        if not page_answers:
            continue

        blocks_summary = [
            {
                "answer_id": a.answer_id,
                "detected_question_label": a.detected_question_label,
                "normalized_question_label": a.normalized_question_label,
                "candidate_question_ids": (
                    (a.identifier_candidates or {}).get("candidate_question_ids")
                    if isinstance(a.identifier_candidates, dict)
                    else []
                ),
                "ocr_text": re.sub(
                    r"<\s*smiles\s*>.*?</\s*smiles\s*>",
                    "[CORRUPTED_OCR_REGION: READ HANDWRITTEN MATH FROM IMAGE]",
                    a.answer_text_normalized[:700],
                    flags=re.IGNORECASE | re.DOTALL,
                ),
                "ocr_anomalies": [an.get("raw_excerpt") for an in (a.ocr_anomalies or [])],
                "verification_reasons": a.visual_verification_reasons[:4],
                "answer_pages": a.answer_page_numbers,
            }
            for a in page_answers
        ]

        crop_paths: list[Path] = []
        if images_by_name:
            for a in page_answers:
                for ref in a.image_assets:
                    if ref in images_by_name and images_by_name[ref] not in crop_paths:
                        crop_paths.append(images_by_name[ref])

        payload, err = verifier.verify_answer_page_early_recovery(
            page_number=page_num,
            page_image_path=page_img,
            blocks_summary=blocks_summary,
            valid_question_ids=sorted(valid_qids),
            extra_crop_paths=crop_paths[:2],
        )
        if err or not payload:
            report["pages_skipped"].append({"page": page_num, "reason": err or "Empty visual response."})
            report["notes"].append(f"Early recovery on answer page {page_num} failed/skipped: {err}")
            continue

        report["pages_inspected"].append(page_num)

        # Record teacher total marks reference from page 1 if explicitly present (never copy Full Marks)
        t_ref = payload.get("teacher_total_marks_reference")
        if t_ref and current_inv.teacher_total_marks_reference is None:
            if isinstance(t_ref, dict):
                current_inv.teacher_total_marks_reference = t_ref
            elif isinstance(t_ref, str) and t_ref.strip():
                current_inv.teacher_total_marks_reference = {"raw": t_ref.strip(), "page_number": page_num}

        # Apply verified block transcriptions & identifier confirmations
        ans_by_id = {a.answer_id: a for a in current_inv.answers}
        for vb in payload.get("verified_blocks") or []:
            aid = str(vb.get("answer_id") or "").strip()
            ans = ans_by_id.get(aid)
            if ans is None:
                continue

            v_text = str(vb.get("visual_transcription") or "").strip()
            if v_text:
                # If this answer spans multiple pages and already has visual transcription from an earlier page,
                # append cleanly rather than overwriting earlier page's verified working!
                if ans.visual_transcription and len(ans.answer_page_numbers) > 1 and page_num > min(ans.answer_page_numbers):
                    if v_text not in ans.visual_transcription:
                        ans.visual_transcription = (ans.visual_transcription + "\n" + v_text).strip()
                else:
                    ans.visual_transcription = v_text
                ans.answer_text_final = ans.visual_transcription

            # Relabel ONLY if visual verifier confirmed a valid exam ID that does NOT collide
            # with another distinct answer block's existing label (prevents overwriting 2.i with 2.ii!)
            v_norm_raw = str(vb.get("normalized_question_label") or "").strip()
            v_det = str(vb.get("detected_question_label") or "").strip()
            if v_norm_raw:
                v_norm = _normalize_recovered_qid(v_norm_raw)
                other_labels = {
                    a.normalized_question_label
                    for a in current_inv.answers
                    if a.answer_id != aid and a.normalized_question_label
                }
                cand_ids = (
                    (ans.identifier_candidates or {}).get("candidate_question_ids")
                    if isinstance(ans.identifier_candidates, dict)
                    else None
                )
                label_allowed = (
                    (v_norm in valid_qids or v_norm in valid_parents)
                    and (v_norm == ans.normalized_question_label or v_norm not in other_labels)
                    and (not cand_ids or v_norm in cand_ids or ans.normalized_question_label not in valid_qids)
                )
                if label_allowed and (
                    v_norm != ans.normalized_question_label
                    or ans.identifier_confidence in {"low", "medium", "uncertain"}
                ):
                    event_counter += 1
                    current_inv, ev = relabel_answer_block(
                        current_inv,
                        answer_id=aid,
                        new_normalized_label=v_norm,
                        new_detected_label=v_det or ans.detected_question_label,
                        new_confidence="high",
                        reason=f"Early visual page-{page_num} recovery confirmed handwritten label '{v_det or v_norm}'.",
                        triggered_by="early_visual_recovery",
                        event_counter=event_counter,
                    )
                    transformations.append(ev)
                    ans_by_id = {a.answer_id: a for a in current_inv.answers}
                    ans = ans_by_id[aid]

            v_state = str(vb.get("answer_state") or "").strip().lower()
            if v_state in {"answered", "partially_answered", "crossed_out", "diagram_only", "unreadable", "uncertain"}:
                if not (len(ans.answer_page_numbers) > 1 and ans.answer_state == "answered" and v_state == "partially_answered"):
                    ans.answer_state = v_state  # type: ignore[assignment]

            for co in vb.get("crossed_out_content") or []:
                s_co = str(co).strip()
                if s_co and s_co not in ans.crossed_out_content:
                    ans.crossed_out_content.append(s_co)

            for corr in vb.get("corrections") or []:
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
                        )
                    )

            for ta in vb.get("teacher_annotations") or []:
                if isinstance(ta, dict):
                    atype = str(ta.get("annotation_type") or "other").strip().lower()
                    if atype not in {"tick", "cross", "marks_awarded", "comment", "correction", "circle", "other"}:
                        atype = "other"
                    ans.teacher_annotations.append(
                        TeacherAnnotation(
                            annotation_type=atype,  # type: ignore[arg-type]
                            text=str(ta.get("text") or "").strip(),
                            marks_awarded=ta.get("marks_awarded"),
                            page_number=page_num,
                        )
                    )
                elif isinstance(ta, str) and ta.strip():
                    ans.teacher_annotations.append(
                        TeacherAnnotation(annotation_type="other", text=ta.strip(), page_number=page_num)
                    )

            for uo in vb.get("uncertain_observations") or []:
                s_uo = str(uo).strip()
                if s_uo and s_uo not in ans.uncertain_observations:
                    ans.uncertain_observations.append(s_uo)

            # Mark OCR modality anomalies (e.g., <smiles>) as visually resolved ONLY if <smiles> is gone from transcription!
            still_has_smiles = "<smiles>" in (ans.visual_transcription or "").lower()
            if ans.ocr_anomalies and ans.visual_transcription and not still_has_smiles:
                for anom in ans.ocr_anomalies:
                    if isinstance(anom, dict) and anom.get("resolution_status") != "visually_resolved":
                        anom["resolution_status"] = "visually_resolved"
                        anom["resolved_transcription"] = ans.visual_transcription[:240]
                        report["anomalies_resolved"].append(
                            {"answer_id": aid, "anomaly_id": anom.get("anomaly_id"), "page": page_num}
                        )

            ans.visual_verification_used = True
            ans.requires_visual_verification = bool(still_has_smiles)
            ans.extraction_status = "needs_visual_verification" if still_has_smiles else "visually_verified"
            ans.transcription_confidence = "low" if still_has_smiles else ("high" if not ans.uncertain_observations else "medium")
            if aid not in report["blocks_verified"]:
                report["blocks_verified"].append(aid)

        # Apply any visual split proposals for merged multi-answer blocks on this page
        for sp in payload.get("split_proposals") or []:
            if not isinstance(sp, dict):
                continue
            src_aid = str(sp.get("source_answer_id") or "").strip()
            frags = sp.get("fragments") or []
            if not src_aid or len(frags) < 2:
                continue
            if not any(a.answer_id == src_aid for a in current_inv.answers):
                continue
            norm_frags: list[dict[str, Any]] = []
            for f in frags:
                if not isinstance(f, dict):
                    continue
                nl = _normalize_recovered_qid(str(f.get("normalized_question_label") or ""))
                vt = str(f.get("visual_transcription") or "").strip()
                if not vt:
                    continue
                norm_frags.append(
                    {
                        "detected_question_label": str(f.get("detected_question_label") or nl),
                        "normalized_question_label": nl,
                        "visual_transcription": vt,
                        "answer_text_final": vt,
                        "answer_state": str(f.get("answer_state") or "answered"),
                        "identifier_confidence": "high" if nl in valid_qids else "medium",
                        "visual_verification_used": True,
                    }
                )
            if len(norm_frags) >= 2:
                event_counter += 1
                current_inv, ev = split_answer_block(
                    current_inv,
                    answer_id=src_aid,
                    fragments=norm_frags,
                    reason=str(sp.get("reason") or f"Early page-{page_num} visual recovery split merged block."),
                    triggered_by="early_visual_recovery",
                    event_counter=event_counter,
                )
                transformations.append(ev)

    report["transformations_applied"] = len(transformations)
    return current_inv, transformations, report
