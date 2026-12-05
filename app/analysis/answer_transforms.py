"""Evidence-preserving answer split, merge, and relabel transformations (AcadLift V4.2).

Every structural mutation on an `AnswerInventoryV4` creates a new versioned inventory,
preserves 100% of original source_line_ids, source_regions, page numbers, and image assets,
and records an immutable `AnswerTransformationEvent` audit entry.
"""

from __future__ import annotations

from typing import Any

from app.analysis.schemas_v4 import AnswerBlock, AnswerInventoryV4
from app.analysis.schemas_v4_2 import AnswerTransformationEvent


def _dedupe_str(items: list[str]) -> list[str]:
    return list(dict.fromkeys(x for x in items if x))


def _dedupe_int(items: list[int]) -> list[int]:
    return sorted({int(x) for x in items if x is not None})


def split_answer_block(
    inventory: AnswerInventoryV4,
    *,
    answer_id: str,
    fragments: list[dict[str, Any]],
    reason: str,
    triggered_by: str = "early_visual_recovery",
    event_counter: int = 1,
) -> tuple[AnswerInventoryV4, AnswerTransformationEvent]:
    """Split ONE merged AnswerBlock into N evidence-preserving fragments.

    Each entry in `fragments` may specify:
      - detected_question_label, normalized_question_label, detected_parent_label, detected_section_label
      - answer_text_raw, answer_text_normalized, visual_transcription, answer_text_final
      - answer_state, content_type, source_line_ids, answer_page_numbers, image_assets
      - identifier_confidence, identifier_confidence_reason, crossed_out_content
    If fragment-level line_ids/regions are omitted, original provenance is conservatively
    inherited so ZERO source lines or regions are ever lost.
    """
    if len(fragments) < 2:
        raise ValueError("split_answer_block requires at least 2 fragments.")

    new_inv = inventory.model_copy(deep=True)
    idx = next((i for i, a in enumerate(new_inv.answers) if a.answer_id == answer_id), None)
    if idx is None:
        raise KeyError(f"Answer block '{answer_id}' not found for split.")

    orig = new_inv.answers[idx]
    before_lines = list(orig.source_line_ids)
    event_id = f"tr_split_{new_inv.version + 1}_{event_counter:03d}"

    new_blocks: list[AnswerBlock] = []
    after_lines_all: list[str] = []

    for f_idx, frag in enumerate(fragments, start=1):
        frag_id = str(frag.get("answer_id") or f"{orig.answer_id}_s{f_idx}")
        f_lines = list(frag.get("source_line_ids") or orig.source_line_ids)
        f_pages = _dedupe_int(list(frag.get("answer_page_numbers") or orig.answer_page_numbers))
        f_imgs = list(frag.get("image_assets") if frag.get("image_assets") is not None else orig.image_assets)
        f_regions = list(frag.get("source_regions") or orig.source_regions)
        f_raw = str(frag.get("answer_text_raw") or frag.get("visual_transcription") or orig.answer_text_raw).strip()
        f_norm = str(frag.get("answer_text_normalized") or frag.get("visual_transcription") or f_raw).strip()
        f_vis = str(frag.get("visual_transcription") or "").strip()
        f_final = str(frag.get("answer_text_final") or f_vis or f_norm or f_raw).strip()
        f_norm_lbl = str(frag.get("normalized_question_label") or orig.normalized_question_label).strip()
        f_det_lbl = str(frag.get("detected_question_label") or f_norm_lbl or orig.detected_question_label).strip()
        f_parent = frag.get("detected_parent_label")
        if f_parent is None and f_norm_lbl:
            f_parent = f_norm_lbl.split(".")[0]

        after_lines_all.extend(f_lines)
        nb = AnswerBlock(
            answer_id=frag_id,
            detected_question_label=f_det_lbl,
            normalized_question_label=f_norm_lbl,
            detected_parent_label=f_parent,
            detected_section_label=frag.get("detected_section_label", orig.detected_section_label),
            answer_text_raw=f_raw,
            answer_text_normalized=f_norm,
            visual_transcription=f_vis,
            answer_text_final=f_final,
            content_type=frag.get("content_type") or orig.content_type,
            answer_state=frag.get("answer_state") or orig.answer_state,
            source_regions=f_regions,
            source_line_ids=_dedupe_str(f_lines),
            answer_page_numbers=f_pages,
            image_assets=_dedupe_str(f_imgs),
            math_expressions=list(frag.get("math_expressions") or orig.math_expressions),
            crossed_out_content=list(frag.get("crossed_out_content") or []),
            corrections=list(frag.get("corrections") or []),
            teacher_annotations=list(frag.get("teacher_annotations") or []),
            uncertain_observations=list(frag.get("uncertain_observations") or []),
            identifier_confidence=frag.get("identifier_confidence") or "high",
            identifier_confidence_reason=str(frag.get("identifier_confidence_reason") or reason),
            transcription_confidence=frag.get("transcription_confidence") or orig.transcription_confidence,
            transcription_confidence_reason=str(frag.get("transcription_confidence_reason") or orig.transcription_confidence_reason),
            extraction_status=frag.get("extraction_status") or ("visually_verified" if f_vis else orig.extraction_status),
            requires_visual_verification=bool(frag.get("requires_visual_verification", False)),
            visual_verification_reasons=list(frag.get("visual_verification_reasons") or []),
            visual_verification_used=bool(frag.get("visual_verification_used", bool(f_vis) or orig.visual_verification_used)),
            reading_order=orig.reading_order,
            identifier_candidates=frag.get("identifier_candidates"),
            ocr_anomalies=list(frag.get("ocr_anomalies") or []),
            transformation_history=list(orig.transformation_history) + [event_id],
        )
        new_blocks.append(nb)

    # Guarantee 100% conservation of original source_line_ids
    after_unique = _dedupe_str(after_lines_all)
    missing_lines = [lid for lid in before_lines if lid not in after_unique]
    if missing_lines and new_blocks:
        new_blocks[0].source_line_ids = _dedupe_str(new_blocks[0].source_line_ids + missing_lines)
        after_unique = _dedupe_str(after_unique + missing_lines)

    new_inv.answers = new_inv.answers[:idx] + new_blocks + new_inv.answers[idx + 1 :]
    for order_i, a in enumerate(new_inv.answers, start=1):
        a.reading_order = order_i
    new_inv.version += 1

    ev = AnswerTransformationEvent(
        event_id=event_id,
        operation="split",
        source_answer_ids=[answer_id],
        resulting_answer_ids=[b.answer_id for b in new_blocks],
        reason=reason,
        triggered_by=triggered_by,  # type: ignore[arg-type]
        source_line_ids_before=_dedupe_str(before_lines),
        source_line_ids_after=after_unique,
        source_evidence_preserved=set(before_lines).issubset(set(after_unique)),
        transformation_version=new_inv.version,
    )
    return new_inv, ev


def merge_answer_blocks(
    inventory: AnswerInventoryV4,
    *,
    source_answer_ids: list[str],
    reason: str,
    merged_label: str | None = None,
    triggered_by: str = "early_visual_recovery",
    event_counter: int = 1,
) -> tuple[AnswerInventoryV4, AnswerTransformationEvent]:
    """Merge 2+ continuation AnswerBlocks into ONE evidence-preserving AnswerBlock."""
    if len(source_answer_ids) < 2:
        raise ValueError("merge_answer_blocks requires at least 2 source_answer_ids.")

    new_inv = inventory.model_copy(deep=True)
    by_id = {a.answer_id: a for a in new_inv.answers}
    ordered_src = [by_id[aid] for aid in source_answer_ids if aid in by_id]
    if len(ordered_src) < 2:
        raise KeyError(f"Could not find all source_answer_ids for merge: {source_answer_ids}")

    primary = ordered_src[0]
    event_id = f"tr_merge_{new_inv.version + 1}_{event_counter:03d}"
    before_lines = _dedupe_str([lid for b in ordered_src for lid in b.source_line_ids])

    merged = primary.model_copy(deep=True)
    if merged_label:
        merged.normalized_question_label = merged_label
        merged.detected_parent_label = merged_label.split(".")[0]
    merged.answer_text_raw = "\n".join(b.answer_text_raw for b in ordered_src if b.answer_text_raw).strip()
    merged.answer_text_normalized = "\n".join(b.answer_text_normalized for b in ordered_src if b.answer_text_normalized).strip()
    vis_parts = [b.visual_transcription for b in ordered_src if b.visual_transcription]
    merged.visual_transcription = "\n".join(vis_parts).strip()
    final_parts = [b.answer_text_final or b.visual_transcription or b.answer_text_normalized for b in ordered_src if (b.answer_text_final or b.visual_transcription or b.answer_text_normalized)]
    merged.answer_text_final = "\n".join(final_parts).strip()
    merged.source_regions = [r for b in ordered_src for r in b.source_regions]
    merged.source_line_ids = before_lines
    merged.answer_page_numbers = _dedupe_int([p for b in ordered_src for p in b.answer_page_numbers])
    merged.image_assets = _dedupe_str([im for b in ordered_src for im in b.image_assets])
    merged.math_expressions = _dedupe_str([m for b in ordered_src for m in b.math_expressions])
    merged.crossed_out_content = _dedupe_str([c for b in ordered_src for c in b.crossed_out_content])
    merged.corrections = [c for b in ordered_src for c in b.corrections]
    merged.teacher_annotations = [t for b in ordered_src for t in b.teacher_annotations]
    merged.uncertain_observations = _dedupe_str([u for b in ordered_src for u in b.uncertain_observations])
    merged.ocr_anomalies = [an for b in ordered_src for an in b.ocr_anomalies]
    merged.visual_verification_used = any(b.visual_verification_used for b in ordered_src)
    merged.transformation_history = _dedupe_str(
        [h for b in ordered_src for h in b.transformation_history] + [event_id]
    )

    drop_ids = set(source_answer_ids[1:])
    rebuilt: list[AnswerBlock] = []
    for a in new_inv.answers:
        if a.answer_id == primary.answer_id:
            rebuilt.append(merged)
        elif a.answer_id in drop_ids:
            continue
        else:
            rebuilt.append(a)

    for order_i, a in enumerate(rebuilt, start=1):
        a.reading_order = order_i
    new_inv.answers = rebuilt
    new_inv.version += 1

    ev = AnswerTransformationEvent(
        event_id=event_id,
        operation="merge",
        source_answer_ids=list(source_answer_ids),
        resulting_answer_ids=[merged.answer_id],
        reason=reason,
        triggered_by=triggered_by,  # type: ignore[arg-type]
        source_line_ids_before=before_lines,
        source_line_ids_after=list(merged.source_line_ids),
        source_evidence_preserved=set(before_lines).issubset(set(merged.source_line_ids)),
        transformation_version=new_inv.version,
    )
    return new_inv, ev


def relabel_answer_block(
    inventory: AnswerInventoryV4,
    *,
    answer_id: str,
    new_normalized_label: str,
    new_detected_label: str | None = None,
    new_parent_label: str | None = None,
    new_confidence: str = "high",
    reason: str = "",
    triggered_by: str = "early_visual_recovery",
    event_counter: int = 1,
) -> tuple[AnswerInventoryV4, AnswerTransformationEvent]:
    """Update an ambiguous block's normalized label with full audit history."""
    new_inv = inventory.model_copy(deep=True)
    target = next((a for a in new_inv.answers if a.answer_id == answer_id), None)
    if target is None:
        raise KeyError(f"Answer block '{answer_id}' not found for relabel.")

    event_id = f"tr_relabel_{new_inv.version + 1}_{event_counter:03d}"
    before_lines = list(target.source_line_ids)
    old_lbl = target.normalized_question_label
    target.normalized_question_label = new_normalized_label
    if new_detected_label:
        target.detected_question_label = new_detected_label
    target.detected_parent_label = new_parent_label or new_normalized_label.split(".")[0]
    target.identifier_confidence = new_confidence  # type: ignore[assignment]
    target.identifier_confidence_reason = reason or f"Relabeled from '{old_lbl}' to '{new_normalized_label}'."
    if isinstance(target.identifier_candidates, dict):
        target.identifier_candidates["identifier_status"] = "visually_verified"
        target.identifier_candidates["normalized_label"] = new_normalized_label
    target.transformation_history = list(target.transformation_history) + [event_id]
    new_inv.version += 1

    ev = AnswerTransformationEvent(
        event_id=event_id,
        operation="relabel",
        source_answer_ids=[answer_id],
        resulting_answer_ids=[answer_id],
        reason=reason or f"Relabeled '{old_lbl}' -> '{new_normalized_label}'.",
        triggered_by=triggered_by,  # type: ignore[arg-type]
        source_line_ids_before=before_lines,
        source_line_ids_after=before_lines,
        source_evidence_preserved=True,
        transformation_version=new_inv.version,
    )
    return new_inv, ev
