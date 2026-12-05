"""Stage A0 -> A1 || A2 -> A3 -> A4 -> Recovery V4 pipeline orchestrator.

Bridges the new modular V4 extraction, mapping, validation, and recovery stages
with runner.py's Stage B (per-unit evaluation) and Stage C (learning profile),
while maintaining backward-compatible artifacts and structured observability.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.analysis.answer_extractor import extract_answer_inventory
from app.analysis.budget_manager import AdaptiveVerificationBudget
from app.analysis.early_recovery import run_early_answer_page_recovery
from app.analysis.exam_preflight import run_examination_preflight
from app.analysis.mapper import map_answers_to_questions
from app.analysis.math_working_extractor import (
    extract_all_mathematical_working,
    extract_all_mcq_student_responses,
)
from app.analysis.metrics import build_evidence_manifest, compute_operational_metrics
from app.analysis.mmd_parser import reconstruct_document
from app.analysis.models import (
    AnswerInventory,
    AnswerInventoryItem,
    ExtractedQuestion,
    ExtractionResult,
    QuestionInventory,
    QuestionInventoryItem,
    SourceRegion,
)
from app.analysis.question_extractor import (
    apply_question_visual_verification,
    extract_question_inventory,
)
from app.analysis.recovery import RecoveryConfig, run_bounded_recovery
from app.analysis.schemas_v4 import (
    AnswerInventoryV4,
    MappedQuestionUnit,
    MappingResultV4,
    MappingValidationReport,
    NormalizedDocument,
    QuestionInventoryV4,
)
from app.analysis.schemas_v4_2 import (
    AnswerTransformationEvent,
    EvaluationReadinessDecision,
    ExaminationPreflight,
    MathematicalWorkingRecord,
    MCQStudentResponseRecord,
    VerificationBudgetReport,
)
from app.analysis.validator import build_evaluation_readiness_decision, validate_mapping
from app.analysis.visual_verifier import VerificationBudget, VisualVerifier

logger = logging.getLogger("acadlift.pipeline_v4")


@dataclass
class StageAPipelineResult:
    question_doc: NormalizedDocument
    answer_doc: NormalizedDocument
    question_inventory_initial: QuestionInventoryV4
    answer_inventory_initial: AnswerInventoryV4
    mapping_before_validation: MappingResultV4
    validation_initial: MappingValidationReport
    recovery_history: list[dict[str, Any]]
    question_inventory_final: QuestionInventoryV4
    answer_inventory_final: AnswerInventoryV4
    mapping_final: MappingResultV4
    validation_final: MappingValidationReport
    evidence_manifest: dict[str, Any]
    operational_metrics: dict[str, Any]
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    execution_trace: list[dict[str, Any]] = field(default_factory=list)
    # V4.2 Phase 1 artifacts (backward-compatible optional defaults)
    preflight: ExaminationPreflight | None = None
    answer_inventory_pre_recovery: AnswerInventoryV4 | None = None
    transformation_history: list[AnswerTransformationEvent] = field(default_factory=list)
    early_recovery_report: dict[str, Any] = field(default_factory=dict)
    mathematical_working: list[MathematicalWorkingRecord] = field(default_factory=list)
    mcq_student_responses: list[MCQStudentResponseRecord] = field(default_factory=list)
    budget_report: VerificationBudgetReport | None = None
    evaluation_readiness_decision: EvaluationReadinessDecision | None = None


def run_v4_stages_a(
    *,
    submission_id: str,
    input_mode: str,
    question_mmd: str,
    question_lines: dict | list | None,
    question_images_dir: Path | None,
    question_page_renders: dict[int, Path],
    answer_mmd: str,
    answer_lines: dict | list | None,
    answer_images_dir: Path | None,
    answer_page_renders: dict[int, Path],
    syllabus: dict[str, Any] | None = None,
    subject_hint: str | None = None,
    verifier: VisualVerifier | None = None,
    recovered_crops_dir: Path | None = None,
    recovery_config: RecoveryConfig | None = None,
    question_pack_dir: str = "",
    answer_pack_dir: str = "",
    debug_calls: list[dict[str, Any]] | None = None,
) -> StageAPipelineResult:
    """Execute A0 -> (A1 || A2) -> A3 -> A4 -> Bounded Recovery with full traceability."""
    timings: dict[str, float] = {}
    trace: list[dict[str, Any]] = []
    calls = debug_calls if debug_calls is not None else []

    q_imgs_by_name = (
        {p.name: p for p in question_images_dir.iterdir() if p.is_file()}
        if question_images_dir and question_images_dir.is_dir()
        else {}
    )
    a_imgs_by_name = (
        {p.name: p for p in answer_images_dir.iterdir() if p.is_file()}
        if answer_images_dir and answer_images_dir.is_dir()
        else {}
    )

    # ------------------------------------------------------------------
    # Stage A0: OCR normalization and document structure reconstruction
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    q_doc = reconstruct_document(
        document_id=f"{submission_id}_questions",
        document_type="question_paper" if input_mode == "separate" else "combined",
        mmd_text=question_mmd,
        lines_data=question_lines,
        images_dir=question_images_dir,
        page_renders=question_page_renders,
        source_pack_dir=question_pack_dir,
    )
    a_doc = reconstruct_document(
        document_id=f"{submission_id}_answers",
        document_type="answer_script" if input_mode == "separate" else "combined",
        mmd_text=answer_mmd,
        lines_data=answer_lines,
        images_dir=answer_images_dir,
        page_renders=answer_page_renders,
        source_pack_dir=answer_pack_dir,
    )
    timings["A0_normalize_ms"] = round((time.monotonic() - t0) * 1000, 1)
    trace.append(
        {
            "stage": "A0",
            "duration_ms": timings["A0_normalize_ms"],
            "question_blocks": len(q_doc.blocks),
            "question_assets": len(q_doc.image_assets),
            "answer_blocks": len(a_doc.blocks),
            "answer_assets": len(a_doc.image_assets),
        }
    )

    # ------------------------------------------------------------------
    # Stage A0.5: Examination Preflight & Adaptive Budget Calibration
    # ------------------------------------------------------------------
    t_pre = time.monotonic()
    preflight = run_examination_preflight(
        question_doc=q_doc,
        answer_doc=a_doc,
        submission_id=submission_id,
        subject_hint=subject_hint,
    )
    resolved_subject = preflight.subject.value or subject_hint
    # Upgrade default flat VerificationBudget(max_calls=12) to stage-reserved AdaptiveVerificationBudget
    if verifier is not None and isinstance(verifier.budget, VerificationBudget) and verifier.budget.calls_used == 0 and verifier.budget.max_calls == 12:
        verifier.budget = AdaptiveVerificationBudget.from_preflight(preflight)
    timings["A0_5_preflight_ms"] = round((time.monotonic() - t_pre) * 1000, 1)
    trace.append(
        {
            "stage": "A0_5_preflight",
            "duration_ms": timings["A0_5_preflight_ms"],
            "subject": preflight.subject.value,
            "board": preflight.board.value,
            "declared_max_marks": preflight.declared_max_marks.value,
            "requires_early_visual_recovery": preflight.requires_early_visual_recovery,
            "recommended_strategy": preflight.recommended_verification_strategy,
            "budget_total_cap": verifier.budget.max_calls if verifier is not None else 0,
        }
    )

    # ------------------------------------------------------------------
    # Stage A1 (Questions) & Stage A2 (Answers) — Independent & Concurrent
    # ------------------------------------------------------------------
    t1 = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_q = pool.submit(
            extract_question_inventory,
            q_doc,
            syllabus=syllabus,
            subject_hint=resolved_subject,
            verifier=None,  # targeted visual verification runs cleanly right below using reserved stage budget
            page_renders=question_page_renders,
            images_by_name=q_imgs_by_name,
            version=1,
        )
        fut_a = pool.submit(
            extract_answer_inventory,
            a_doc,
            verifier=None,
            page_renders=answer_page_renders,
            images_by_name=a_imgs_by_name,
            version=1,
        )
        q_inv_init = fut_q.result()
        a_inv_raw = fut_a.result()
    timings["A1_A2_extract_ms"] = round((time.monotonic() - t1) * 1000, 1)
    trace.append(
        {
            "stage": "A1_A2_independent",
            "duration_ms": timings["A1_A2_extract_ms"],
            "sections": len(q_inv_init.sections),
            "parent_questions": len(q_inv_init.parent_questions),
            "assessable_units": len(q_inv_init.assessable_units),
            "answer_blocks": len(a_inv_raw.answers),
            "questions_flagged_visual": sum(1 for u in q_inv_init.assessable_units if u.requires_visual_verification),
            "answers_flagged_visual": sum(1 for a in a_inv_raw.answers if a.requires_visual_verification),
        }
    )

    # ------------------------------------------------------------------
    # Stage A1.5 & A2.5: Early Question & Answer-Page Multimodal Recovery (BEFORE Stage A3!)
    # Uses stage-reserved budget so mapping ambiguity can NEVER starve page verification!
    # ------------------------------------------------------------------
    t_er = time.monotonic()
    q_inv_work = q_inv_init.model_copy(deep=True)
    if verifier is not None and verifier.enabled and question_page_renders:
        if any(u.requires_visual_verification for u in q_inv_work.assessable_units):
            q_vis_notes = apply_question_visual_verification(
                q_inv_work,
                verifier=verifier,
                page_renders=question_page_renders,
                images_by_name=q_imgs_by_name,
            )
            if q_vis_notes:
                q_inv_work.extraction_warnings.extend(q_vis_notes)
                q_inv_work.version += 1
                q_inv_work.seal()

    a_inv_init, transformations, early_recovery_report = run_early_answer_page_recovery(
        a_inv_raw,
        question_inventory=q_inv_work,
        preflight=preflight,
        verifier=verifier,
        page_renders=answer_page_renders,
        images_by_name=a_imgs_by_name,
    )
    if verifier is not None and isinstance(verifier.budget, AdaptiveVerificationBudget):
        verifier.budget.release_stage_reservation("early_answer_pages")
    timings["A2_5_early_visual_recovery_ms"] = round((time.monotonic() - t_er) * 1000, 1)
    trace.append(
        {
            "stage": "A2_5_early_visual_recovery",
            "duration_ms": timings["A2_5_early_visual_recovery_ms"],
            "executed": early_recovery_report.get("executed", False),
            "pages_inspected": early_recovery_report.get("pages_inspected", []),
            "blocks_verified": len(early_recovery_report.get("blocks_verified") or []),
            "anomalies_resolved": len(early_recovery_report.get("anomalies_resolved") or []),
            "transformations": len(transformations),
        }
    )

    # ------------------------------------------------------------------
    # Stage A3: Initial hybrid 4-level mapping (before validation/recovery)
    # ------------------------------------------------------------------
    t2 = time.monotonic()
    mapping_init = map_answers_to_questions(
        q_inv_work,
        a_inv_init,
        input_mode=input_mode,
        verifier=verifier,
        answer_page_renders=answer_page_renders,
        mapping_version=1,
    )
    timings["A3_map_initial_ms"] = round((time.monotonic() - t2) * 1000, 1)
    trace.append(
        {
            "stage": "A3_initial",
            "duration_ms": timings["A3_map_initial_ms"],
            "mapped_units": len(mapping_init.mapped_units),
            "unmapped_answers": len(mapping_init.unmapped_answers),
            "strategy_summary": dict(mapping_init.strategy_summary),
        }
    )

    # ------------------------------------------------------------------
    # Stage A4: Initial mandatory validation gate
    # ------------------------------------------------------------------
    t3 = time.monotonic()
    val_init = validate_mapping(
        q_inv_work,
        a_inv_init,
        mapping_init,
        question_images_by_name=q_imgs_by_name,
        answer_images_by_name=a_imgs_by_name,
    )
    timings["A4_validate_initial_ms"] = round((time.monotonic() - t3) * 1000, 1)
    trace.append(
        {
            "stage": "A4_initial",
            "duration_ms": timings["A4_validate_initial_ms"],
            "validation_status": val_init.validation_status,
            "evaluation_allowed": val_init.evaluation_allowed,
            "errors": len(val_init.errors),
            "warnings": len(val_init.warnings),
        }
    )

    # ------------------------------------------------------------------
    # Bounded targeted recovery (visual verification, crop recovery, re-map)
    # ------------------------------------------------------------------
    t4 = time.monotonic()
    outcome = run_bounded_recovery(
        question_doc=q_doc,
        answer_doc=a_doc,
        question_inventory=q_inv_work,
        answer_inventory=a_inv_init,
        mapping=mapping_init,
        initial_validation=val_init,
        input_mode=input_mode,
        verifier=verifier,
        question_page_renders=question_page_renders,
        answer_page_renders=answer_page_renders,
        question_images_by_name=q_imgs_by_name,
        answer_images_by_name=a_imgs_by_name,
        recovered_crops_dir=recovered_crops_dir,
        config=recovery_config,
    )
    timings["A4_recovery_ms"] = round((time.monotonic() - t4) * 1000, 1)
    trace.append(
        {
            "stage": "A4_recovery_final",
            "duration_ms": timings["A4_recovery_ms"],
            "recovery_required": outcome.recovery_required,
            "final_validation_status": outcome.validation.validation_status,
            "evaluation_allowed": outcome.validation.evaluation_allowed,
            "final_errors": len(outcome.validation.errors),
            "final_warnings": len(outcome.validation.warnings),
        }
    )

    # Extract structured mathematical working, explicit MCQ responses, budget report, and fail-safe readiness gate
    qid_by_aid: dict[str, str] = {}
    for mu in outcome.mapping.mapped_units:
        for aid in mu.answer_ids:
            qid_by_aid[aid] = mu.canonical_question_id
    math_working = extract_all_mathematical_working(
        outcome.answer_inventory.answers,
        qid_by_answer_id=qid_by_aid,
    )
    mcq_responses = extract_all_mcq_student_responses(
        outcome.answer_inventory.answers,
        question_inventory=outcome.question_inventory,
        qid_by_answer_id=qid_by_aid,
    )
    budget_report = (
        verifier.budget.to_report()
        if verifier is not None and isinstance(verifier.budget, AdaptiveVerificationBudget)
        else None
    )
    readiness_decision = build_evaluation_readiness_decision(
        questions=outcome.question_inventory,
        answers=outcome.answer_inventory,
        mapping=outcome.mapping,
        validation=outcome.validation,
    )

    manifest = build_evidence_manifest(
        questions=outcome.question_inventory,
        answers=outcome.answer_inventory,
        mapping=outcome.mapping,
    )
    op_metrics = compute_operational_metrics(
        questions=outcome.question_inventory,
        answers=outcome.answer_inventory,
        mapping=outcome.mapping,
        validation=outcome.validation,
        recovery_history=outcome.recovery_history,
        model_calls=calls,
        stage_timings_ms=timings,
    )

    logger.info(
        "Stage A V4.2 complete submission_id=%s subject=%s parents=%d units=%d answers=%d status=%s readiness=%s",
        submission_id,
        preflight.subject.value,
        len(outcome.question_inventory.parent_questions),
        len(outcome.question_inventory.assessable_units),
        len(outcome.answer_inventory.answers),
        outcome.validation.validation_status,
        readiness_decision.evaluation_readiness,
    )

    return StageAPipelineResult(
        question_doc=q_doc,
        answer_doc=a_doc,
        question_inventory_initial=q_inv_init,
        answer_inventory_initial=a_inv_init,
        mapping_before_validation=mapping_init,
        validation_initial=val_init,
        recovery_history=outcome.recovery_history,
        question_inventory_final=outcome.question_inventory,
        answer_inventory_final=outcome.answer_inventory,
        mapping_final=outcome.mapping,
        validation_final=outcome.validation,
        evidence_manifest=manifest,
        operational_metrics=op_metrics,
        stage_timings_ms=timings,
        execution_trace=trace,
        preflight=preflight,
        answer_inventory_pre_recovery=a_inv_raw,
        transformation_history=transformations,
        early_recovery_report=early_recovery_report,
        mathematical_working=math_working,
        mcq_student_responses=mcq_responses,
        budget_report=budget_report,
        evaluation_readiness_decision=readiness_decision,
    )


def format_unit_question_text(unit: MappedQuestionUnit) -> str:
    """Build complete readable question text (shared context + stem + MCQ options)."""
    parts: list[str] = []
    if unit.shared_context.strip():
        parts.append(unit.shared_context.strip())
    stem = (unit.question_text_verified or unit.question_text_raw).strip()
    if stem:
        parts.append(stem)
    if unit.options:
        opt_lines = []
        for opt in unit.options:
            txt = (opt.text_verified or opt.text_raw).strip()
            if opt.image_assets and not txt:
                txt = f"[diagram: {', '.join(opt.image_assets)}]"
            opt_lines.append(f"{opt.label}) {txt}")
        parts.append("\n".join(opt_lines))
    return "\n".join(parts).strip()


def mapped_unit_to_stage_b_package(unit: MappedQuestionUnit) -> dict[str, Any]:
    """Convert one MappedQuestionUnit into a Stage B evaluation payload (ZERO teacher-mark leakage)."""
    full_q_text = format_unit_question_text(unit)
    student_final = (
        unit.visual_transcription or unit.answer_text_final or unit.answer_text_normalized or unit.answer_text_raw
    ).strip()
    return {
        "number": unit.canonical_question_id,
        "canonical_question_id": unit.canonical_question_id,
        "original_question_label": unit.original_question_label,
        "parent_question_id": unit.parent_question_id,
        "question_type": unit.question_type,
        "question_text": full_q_text,
        "shared_context": unit.shared_context,
        "options": [
            {
                "label": o.label,
                "text": o.text_verified or o.text_raw,
                "image_assets": o.image_assets,
                "is_complete": o.is_complete,
            }
            for o in unit.options
        ],
        "max_marks": unit.max_marks,
        "parent_max_marks": unit.parent_max_marks,
        "marks_allocation_status": unit.marks_allocation_status,
        "answer_text_raw": unit.answer_text_raw,
        "answer_text_normalized": unit.answer_text_normalized,
        "verified_transcription": unit.visual_transcription,
        "answer_text_final": student_final,
        "answer_state": unit.answer_state,
        "math_expressions": list(unit.math_expressions),
        "crossed_out_content": list(unit.crossed_out_content),
        "corrections": [c.model_dump() for c in unit.corrections],
        # IMPORTANT: Do NOT expose teacher_annotations or teacher marks to independent grading!
        "page_numbers": list(unit.answer_page_numbers),
        "question_page_numbers": list(unit.question_page_numbers),
        "question_image_refs": list(unit.question_image_assets),
        "answer_image_refs": list(unit.answer_image_assets),
        "image_refs": list(dict.fromkeys(list(unit.question_image_assets) + list(unit.answer_image_assets))),
        "source_line_ids": list(dict.fromkeys(list(unit.question_line_ids) + list(unit.answer_line_ids))),
        "uncertain_observations": list(unit.uncertainty_reasons),
        "topics": list(unit.topics),
        "mapping_method": unit.mapping_method,
        "visual_verification_used": unit.visual_verification_used,
        "requires_mapping_review": unit.requires_review,
    }


def v4_to_compat_extraction(
    questions: QuestionInventoryV4,
    mapping: MappingResultV4,
) -> ExtractionResult:
    """Build backward-compatible ExtractionResult preserving ALL independently assessable units."""
    compat_questions: list[ExtractedQuestion] = []
    for unit in mapping.mapped_units:
        regions = [
            SourceRegion(
                page=r.page_number,
                line_id=r.line_ids[0] if r.line_ids else None,
                region=r.bounding_box.model_dump() if r.bounding_box else None,
                note=r.document_type,
            )
            for r in (list(unit.question_source_regions) + list(unit.answer_source_regions))
        ]
        compat_questions.append(
            ExtractedQuestion(
                number=unit.canonical_question_id,
                question_text=format_unit_question_text(unit),
                answer_text_raw=unit.visual_transcription or unit.answer_text_final or unit.answer_text_raw,
                answer_interpretation="",
                answer_state=unit.answer_state,
                page_numbers=list(unit.answer_page_numbers or unit.question_page_numbers),
                image_refs=list(dict.fromkeys(list(unit.question_image_assets) + list(unit.answer_image_assets))),
                missing_image_refs=[],
                math_expressions=list(unit.math_expressions),
                source_regions=regions,
                source_line_ids=list(dict.fromkeys(list(unit.question_line_ids) + list(unit.answer_line_ids))),
                crossed_out_or_corrected=list(unit.crossed_out_content)
                + [f"{c.original_text} -> {c.corrected_text}" for c in unit.corrections if c.corrected_text],
                teacher_annotations=[t.text for t in unit.teacher_annotations if t.text],
                uncertain_observations=list(unit.uncertainty_reasons),
                subquestions=[],
                topics=list(unit.topics),
            )
        )
    return ExtractionResult(
        student_name=None,  # Keep PII redacted by default
        subject_guess=questions.subject_guess,
        class_level=questions.class_level,
        layout=mapping.layout,
        questions=compat_questions,
        unassociated_image_refs=[],
        ocr_uncertainties=list(questions.ocr_uncertainties),
    )


def v4_to_compat_question_inventory(questions: QuestionInventoryV4) -> QuestionInventory:
    """Backward-compatible QuestionInventory listing every independently assessable unit."""
    items = []
    for u in questions.assessable_units:
        opt_str = ""
        if u.options:
            opt_str = "\n" + "\n".join(f"{o.label}) {o.text_verified or o.text_raw}" for o in u.options)
        stem = (u.shared_context + "\n" if u.shared_context else "") + (u.question_text_verified or u.question_text_raw) + opt_str
        items.append(
            QuestionInventoryItem(
                number=u.canonical_question_id,
                question_text=stem.strip(),
                max_marks=u.max_marks,
                inferred=False,
                page_numbers=list(u.page_numbers),
                source_line_ids=list(u.source_line_ids),
                image_refs=list(u.image_assets),
                subquestions=[],
                topics=list(u.topics),
            )
        )
    return QuestionInventory(
        student_name=None,
        subject_guess=questions.subject_guess,
        class_level=questions.class_level,
        questions=items,
        ocr_uncertainties=list(questions.ocr_uncertainties),
    )


def v4_to_compat_answer_inventory(answers: AnswerInventoryV4) -> AnswerInventory:
    """Backward-compatible AnswerInventory preserving all extracted answer blocks."""
    items = [
        AnswerInventoryItem(
            number_guess=a.normalized_question_label or a.detected_question_label,
            answer_text_raw=a.visual_transcription or a.answer_text_final or a.answer_text_raw,
            answer_interpretation="",
            answer_state=a.answer_state,
            page_numbers=list(a.answer_page_numbers),
            image_refs=list(a.image_assets),
            missing_image_refs=[],
            math_expressions=list(a.math_expressions),
            source_line_ids=list(a.source_line_ids),
            crossed_out_or_corrected=list(a.crossed_out_content),
            teacher_annotations=[t.text for t in a.teacher_annotations if t.text],
            uncertain_observations=list(a.uncertain_observations),
            subanswers=[],
        )
        for a in answers.answers
    ]
    return AnswerInventory(
        answers=items,
        unassociated_image_refs=list(answers.unassociated_image_assets),
        ocr_uncertainties=list(answers.ocr_uncertainties),
    )


def persist_v4_stage_a_artifacts(out_dir: Path, res: StageAPipelineResult) -> None:
    """Persist durable versioned V4 Stage A artifacts under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "question_document_normalized.json": res.question_doc.model_dump(),
        "answer_document_normalized.json": res.answer_doc.model_dump(),
        "question_inventory_v4.json": res.question_inventory_final.model_dump(),
        "answer_inventory_v4.json": res.answer_inventory_final.model_dump(),
        "mapping_candidates.json": {
            "mapping_version": res.mapping_final.mapping_version,
            "candidates": [c.model_dump() for c in res.mapping_final.candidates],
            "unmapped_answers": res.mapping_final.unmapped_answers,
            "merged_continuations": res.mapping_final.merged_continuations,
        },
        "mapping_validation.json": res.validation_final.model_dump(),
        "recovery_history.json": res.recovery_history,
        "evidence_manifest.json": res.evidence_manifest,
        "pipeline_metrics.json": res.operational_metrics,
    }
    for fname, payload in files.items():
        (out_dir / fname).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
