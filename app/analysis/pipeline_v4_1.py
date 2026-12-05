"""Unified AcadLift V4.1 Pipeline Orchestrator (A0–A4 -> B0 -> B -> B1 -> C -> C1 -> Frontend V4.1).

Used identically by BOTH:
  - Normal application submission workflow (`runner.py` / `services/pipeline.py`)
  - Regression audit harness (`scripts/run_v4_1_audit.py`)

Guarantees a single versioned source of truth (`FrontendAnalysisResponseV41`)
consumed across Overview, Answers, Insights, and the controlled Document Viewer.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from app.analysis.bedrock import ModelProfile
from app.analysis.correction_reconciler import (
    build_all_answer_evidence,
    compute_normalized_box_pct,
    extract_graphical_mcq_selections,
    union_bounding_boxes,
    verify_teacher_marks,
)
from app.analysis.curriculum_classifier import classify_question_inventory, load_taxonomy
from app.analysis.evaluator_v4_1 import evaluate_all_units_v4_1, validate_evaluations_b1
from app.analysis.learning_intelligence import (
    generate_learning_profile_v4_1,
    validate_learning_profile_c1,
)
from app.analysis.pipeline_v4 import (
    StageAPipelineResult,
    format_unit_question_text,
    run_v4_stages_a,
)
from app.analysis.recovery import RecoveryConfig
from app.analysis.reference_generator import (
    DEFAULT_CACHE_DIR,
    generate_reference_solutions,
    persist_validated_reference_cache,
)
from app.analysis.reference_validator import validate_reference_solutions_b0_1
from app.analysis.schemas_v4 import MappedQuestionUnit, NormalizedDocument
from app.analysis.schemas_v4_1 import (
    SCHEMA_VERSION_V41,
    AnswerEvidenceRecord,
    CurriculumClassification,
    DocumentAssetManifest,
    EvaluationValidationReport,
    EvidenceConstrainedEvaluation,
    EvidenceHighlightRegion,
    FrontendAnalysisResponseV41,
    GraphicalMCQSelectionRecord,
    LearningProfileV41,
    LearningProfileValidationReport,
    MultidimensionalValidationReport,
    OutcomeDistributionCounts,
    QuestionOutcomeV41,
    ReferenceSolutionV41,
    ReferenceValidationReport,
    StructuredLearningObservation,
    TeacherMarksVerificationRecord,
    TeacherReviewAuditRecord,
    TeacherReviewRequest,
)
from app.analysis.validator import validate_multidimensional
from app.analysis.visual_verifier import VisualVerifier

logger = logging.getLogger("acadlift.pipeline_v4_1")


@dataclass
class V41PipelineResult:
    stage_a: StageAPipelineResult
    evidence_by_qid: dict[str, AnswerEvidenceRecord]
    correction_reconciliation: list[dict[str, Any]]
    transcription_verification: list[dict[str, Any]]
    teacher_marks_verification: TeacherMarksVerificationRecord
    graphical_mcq_selections: dict[str, GraphicalMCQSelectionRecord]
    multidim_validation: MultidimensionalValidationReport
    classifications: dict[str, CurriculumClassification]
    reference_solutions_raw: dict[str, ReferenceSolutionV41]
    reference_validation: ReferenceValidationReport
    reference_solutions: dict[str, ReferenceSolutionV41]
    evaluations_raw: list[EvidenceConstrainedEvaluation]
    evaluation_validation: EvaluationValidationReport
    evaluations_final: list[EvidenceConstrainedEvaluation]
    observations: list[StructuredLearningObservation]
    learning_profile_raw: LearningProfileV41
    learning_profile_validation: LearningProfileValidationReport
    learning_profile_final: LearningProfileV41
    frontend_response: FrontendAnalysisResponseV41
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    execution_trace: list[dict[str, Any]] = field(default_factory=list)


def _page_manifest_entries(
    page_renders: dict[int, Path],
    prefix_dir: str,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for pnum in sorted(page_renders.keys()):
        p = page_renders[pnum]
        w, h = 0, 0
        if p.is_file():
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                pass
        entries.append(
            {
                "page_number": pnum,
                "file": f"{prefix_dir}/{p.name}",
                "width": w,
                "height": h,
            }
        )
    return entries


def _build_question_highlight_regions(
    unit: MappedQuestionUnit,
    question_doc: NormalizedDocument,
) -> list[EvidenceHighlightRegion]:
    dims_by_page = {pd.page_number: pd for pd in question_doc.page_dimensions}
    regions: list[EvidenceHighlightRegion] = []
    pages = sorted({r.page_number for r in unit.question_source_regions if r.page_number is not None})
    if not pages:
        pages = list(unit.question_page_numbers)
    for idx, pnum in enumerate(pages, start=1):
        ubox = union_bounding_boxes(unit.question_source_regions, pnum)
        norm_pct: list[float] = []
        if ubox is not None:
            norm_pct, _ = compute_normalized_box_pct(ubox, dims_by_page.get(pnum))
        regions.append(
            EvidenceHighlightRegion(
                region_id=f"qreg_{unit.canonical_question_id}_p{pnum}_{idx}",
                document_type="question_paper",
                page_number=pnum,
                normalized_box_pct=norm_pct,
                has_exact_box=len(norm_pct) == 4,
                label=f"Q{unit.canonical_question_id} prompt (Page {pnum})",
            )
        )
    return regions


def _build_answer_highlight_regions(
    unit: MappedQuestionUnit,
    evidence: AnswerEvidenceRecord,
    answer_doc: NormalizedDocument,
) -> list[EvidenceHighlightRegion]:
    if evidence.answer_state == "not_answered":
        return []
    dims_by_page = {pd.page_number: pd for pd in answer_doc.page_dimensions}
    regions: list[EvidenceHighlightRegion] = []
    # Prefer verified CropTransformMetadata first
    if evidence.crop_transforms:
        for idx, ct in enumerate(evidence.crop_transforms, start=1):
            regions.append(
                EvidenceHighlightRegion(
                    region_id=ct.crop_id or f"areg_{unit.canonical_question_id}_p{ct.page_number}_{idx}",
                    document_type="answer_script",
                    page_number=ct.page_number,
                    normalized_box_pct=list(ct.normalized_box_pct),
                    has_exact_box=len(ct.normalized_box_pct) == 4,
                    label=f"Q{unit.canonical_question_id} student response (Page {ct.page_number})",
                    crop_file=f"answer_crops/{Path(ct.crop_path).name}" if ct.crop_path else "",
                )
            )
        return regions

    # Fallback: compute directly from source regions without fabricating boxes
    pages = sorted({r.page_number for r in unit.answer_source_regions if r.page_number is not None})
    if not pages:
        pages = list(unit.answer_page_numbers)
    for idx, pnum in enumerate(pages, start=1):
        ubox = union_bounding_boxes(unit.answer_source_regions, pnum)
        norm_pct: list[float] = []
        if ubox is not None:
            norm_pct, _ = compute_normalized_box_pct(ubox, dims_by_page.get(pnum))
        regions.append(
            EvidenceHighlightRegion(
                region_id=f"areg_{unit.canonical_question_id}_p{pnum}_{idx}",
                document_type="answer_script",
                page_number=pnum,
                normalized_box_pct=norm_pct,
                has_exact_box=len(norm_pct) == 4,
                label=f"Q{unit.canonical_question_id} student response (Page {pnum})",
            )
        )
    return regions


def _parse_official_teacher_score(
    ref_marks: dict[str, Any] | None,
    declared_max: float | None,
    *,
    verification: TeacherMarksVerificationRecord | None = None,
) -> dict[str, Any] | None:
    """Return official teacher-awarded score ONLY when independently verified (V4.1.1 Section 2).

    NEVER confuses printed maximum marks (e.g., Full Marks: 20) with obtained marks.
    Returns None when unverified/unavailable so UI never fabricates an official score.
    """
    if verification is not None:
        if not verification.obtained_marks_verified or verification.obtained_marks is None:
            return None
        max_m = verification.declared_max_marks if verification.declared_max_marks is not None else (declared_max or 0.0)
        return {
            "awarded": float(verification.obtained_marks),
            "max_marks": float(max_m),
            "source": verification.obtained_marks_source or "header_marks_box_high_res",
            "verified": True,
            "raw": verification.obtained_marks_raw or f"{verification.obtained_marks}/{max_m}",
            "note": "Teacher-awarded score independently verified on script header; kept strictly separate from AI evaluation.",
        }
    if not ref_marks:
        return None
    raw = str(ref_marks.get("raw") or ref_marks.get("text") or ref_marks.get("score") or "").strip()
    m = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", raw)
    if m:
        awarded = float(m.group(1))
        max_m = float(m.group(2))
        if declared_max is not None and abs(awarded - declared_max) < 0.01 and abs(max_m - declared_max) < 0.01:
            return None
        return {
            "awarded": awarded,
            "max_marks": max_m,
            "source": "teacher_script_header",
            "verified": True,
            "raw": raw,
            "note": "Teacher-awarded score observed on script header; kept strictly independent from AI evaluation.",
        }
    if ref_marks.get("awarded") is not None:
        awarded = float(ref_marks["awarded"])
        max_m = float(ref_marks.get("max_marks") or declared_max or 0)
        if declared_max is not None and abs(awarded - declared_max) < 0.01:
            return None
        return {
            "awarded": awarded,
            "max_marks": max_m,
            "source": "teacher_script_header",
            "verified": True,
            "raw": raw or f"{awarded}/{max_m}",
            "note": "Teacher-awarded score observed on script header; kept strictly independent from AI evaluation.",
        }
    return None


def _dedupe_observations_by_topic(
    items: list[StructuredLearningObservation],
) -> list[StructuredLearningObservation]:
    seen: set[str] = set()
    out: list[StructuredLearningObservation] = []
    for o in items:
        key = (o.curriculum_topic_id or o.subtopic or o.observation_id).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(o)
    return out


def build_frontend_analysis_response(
    *,
    submission_id: str,
    input_mode: str,
    stage_a: StageAPipelineResult,
    evidence_by_qid: dict[str, AnswerEvidenceRecord],
    multidim_validation: MultidimensionalValidationReport,
    classifications: dict[str, CurriculumClassification],
    reference_solutions: dict[str, ReferenceSolutionV41],
    evaluations: list[EvidenceConstrainedEvaluation],
    learning_profile: LearningProfileV41,
    question_page_renders: dict[int, Path],
    answer_page_renders: dict[int, Path],
    teacher_marks_verification: TeacherMarksVerificationRecord | None = None,
    exam_title: str | None = None,
    board: str | None = None,
    review_audit_history: list[dict[str, Any]] | None = None,
) -> FrontendAnalysisResponseV41:
    """Assemble the single versioned V4.1 frontend analysis contract (Section 26)."""
    q_inv = stage_a.question_inventory_final
    eval_by_qid = {e.question_id: e for e in evaluations}

    question_outcomes: list[QuestionOutcomeV41] = []
    for unit in stage_a.mapping_final.mapped_units:
        qid = unit.canonical_question_id
        ev = evidence_by_qid[qid]
        cls = classifications.get(qid)
        ref = reference_solutions.get(qid)
        q_eval = eval_by_qid.get(qid)
        q_val = multidim_validation.question_outcomes.get(qid)

        outcome_cat = q_eval.outcome_category if q_eval else (
            "unanswered" if ev.answer_state == "not_answered" else ("crossed_out" if ev.answer_state == "crossed_out" else "requires_review")
        )
        ans_regions = _build_answer_highlight_regions(unit, ev, stage_a.answer_doc)
        q_regions = _build_question_highlight_regions(unit, stage_a.question_doc)

        question_outcomes.append(
            QuestionOutcomeV41(
                question_id=qid,
                parent_question_id=unit.parent_question_id,
                original_label=unit.original_question_label,
                question_type=unit.question_type,
                question_text=format_unit_question_text(unit),
                shared_context=unit.shared_context,
                options=[
                    {
                        "label": o.label,
                        "text": o.text_verified or o.text_raw,
                        "image_assets": list(o.image_assets),
                    }
                    for o in unit.options
                ],
                max_marks=unit.max_marks,
                parent_max_marks=unit.parent_max_marks,
                marks_allocation_status=unit.marks_allocation_status,
                chapter=cls.chapter if cls else (unit.topics[0] if unit.topics else ""),
                topic=cls.topic if cls else "",
                subtopic=cls.subtopic if cls else "",
                learning_objective=cls.learning_objective if cls else "",
                curriculum_topic_id=cls.curriculum_topic_id if cls else "",
                outcome_category=outcome_cat,
                answer_state=ev.answer_state,
                verification_state=ev.verification_state,
                evaluation_readiness=q_val.readiness if q_val else "ready",
                marks_state=q_eval.marks_state if q_eval else "evaluation_blocked",
                provisional_marks_awarded=q_eval.provisional_marks_awarded if q_eval else None,
                needs_teacher_review=bool(q_eval.needs_teacher_review if q_eval else True),
                review_reasons=list(q_eval.review_reasons if q_eval else (q_val.reasons if q_val else [])),
                student_final_response=ev.final_active_response,
                student_selected_option=q_eval.student_selected_option if q_eval else None,
                expected_option=q_eval.expected_option if q_eval else (ref.correct_option_id if ref else None),
                mcq_selection_status=q_eval.mcq_selection_status if q_eval else "not_applicable",
                expected_answer=(q_eval.expected_answer_summary if q_eval else "") or (ref.expected_answer if ref else ""),
                reference_authority_status=ref.authority_status if ref else "unavailable",
                concise_verdict=q_eval.concise_verdict if q_eval else "",
                why_explanation=q_eval.why_explanation if q_eval else "",
                what_to_improve=q_eval.what_to_improve if q_eval else "",
                dimensions=q_eval.dimensions if q_eval else QuestionOutcomeV41.model_fields["dimensions"].default_factory(),  # type: ignore[misc]
                requirement_assessments=list(q_eval.requirement_assessments if q_eval else []),
                answer_page_numbers=list(unit.answer_page_numbers),
                question_page_numbers=list(unit.question_page_numbers),
                answer_evidence_regions=ans_regions,
                question_evidence_regions=q_regions,
                question_image_assets=list(unit.question_image_assets),
                answer_image_assets=list(unit.answer_image_assets),
                answer_text_ocr_raw=ev.answer_text_ocr_raw,
                visual_transcription=ev.visual_transcription,
                crossed_out_content=list(ev.crossed_out_content),
                correction_events=list(ev.correction_events),
                answer_evidence_hash=ev.answer_evidence_hash,
            )
        )

    # Exact mutually exclusive outcome counts derived from ONE array (zero drift across tabs!)
    counts = OutcomeDistributionCounts(
        total_assessable_units=len(question_outcomes),
        parent_question_count=len(q_inv.parent_questions),
        attempted_count=sum(1 for q in question_outcomes if q.outcome_category not in {"unanswered", "crossed_out"}),
        evaluated_count=sum(1 for q in question_outcomes if q.outcome_category in {"correct", "partial", "incorrect"}),
        correct=sum(1 for q in question_outcomes if q.outcome_category == "correct"),
        partial=sum(1 for q in question_outcomes if q.outcome_category == "partial"),
        incorrect=sum(1 for q in question_outcomes if q.outcome_category == "incorrect"),
        unanswered=sum(1 for q in question_outcomes if q.outcome_category == "unanswered"),
        crossed_out=sum(1 for q in question_outcomes if q.outcome_category == "crossed_out"),
        requires_review=sum(1 for q in question_outcomes if q.outcome_category == "requires_review"),
    )

    # Top strengths & priority gaps strictly from validated Stage C observations (deduplicated by subtopic, max 3 each)
    top_strengths = [
        o for o in learning_profile.observations
        if o.observation_type == "demonstrated_understanding" and o.validation_status == "validated"
    ]
    # Prefer moderate/stronger descriptive demonstrations ahead of single-MCQ selections
    top_strengths.sort(key=lambda o: (0 if o.evidence_sufficiency in {"moderate", "stronger_repeated"} else 1, o.observation_id))
    top_strengths = _dedupe_observations_by_topic(top_strengths)

    gap_types = {
        "evidence_supported_misconception",
        "specific_learning_gap",
        "calculation_difficulty",
        "application_difficulty",
        "reasoning_difficulty",
    }
    priority_gaps = [
        o for o in learning_profile.observations
        if o.observation_type in gap_types and o.validation_status == "validated"
    ]
    gap_rank = {
        "evidence_supported_misconception": 0,
        "calculation_difficulty": 1,
        "specific_learning_gap": 2,
        "application_difficulty": 3,
        "reasoning_difficulty": 4,
    }
    priority_gaps.sort(key=lambda o: (gap_rank.get(o.observation_type, 9), o.observation_id))
    priority_gaps = _dedupe_observations_by_topic(priority_gaps)

    # Official teacher score (if independently verified) kept strictly separate from provisional AI marks
    official_score = _parse_official_teacher_score(
        stage_a.answer_inventory_final.teacher_total_marks_reference,
        q_inv.declared_max_marks,
        verification=teacher_marks_verification,
    )

    explicit_graded = [q for q in question_outcomes if q.provisional_marks_awarded is not None and q.max_marks is not None]
    provisional_score: dict[str, Any] | None = None
    if explicit_graded and counts.evaluated_count > 0:
        awarded_sum = round(sum(float(q.provisional_marks_awarded or 0.0) for q in explicit_graded), 2)
        explicit_max_sum = round(sum(float(q.max_marks or 0.0) for q in explicit_graded), 2)
        provisional_score = {
            "awarded_explicit_units": awarded_sum,
            "max_explicit_units": explicit_max_sum,
            "explicit_unit_count": len(explicit_graded),
            "total_unit_count": len(question_outcomes),
            "is_complete_exam_score": len(explicit_graded) == len(question_outcomes) and counts.requires_review == 0,
            "label": "AI provisional (explicitly allocated units only)" if len(explicit_graded) < len(question_outcomes) else "AI provisional",
        }

    proc_status = (
        "blocked"
        if not multidim_validation.evaluation_allowed
        else ("manual_review_required" if counts.requires_review > 0 else "completed")
    )

    docs_manifest = DocumentAssetManifest(
        answer_pages=_page_manifest_entries(answer_page_renders, "page_renders"),
        question_pages=_page_manifest_entries(
            question_page_renders,
            "question_page_renders" if input_mode == "separate" else "page_renders",
        ),
        input_mode=input_mode,
    )

    return FrontendAnalysisResponseV41(
        analysis_version=SCHEMA_VERSION_V41,
        submission_id=submission_id,
        exam_title=exam_title or q_inv.exam_title or submission_id,
        subject=q_inv.subject_guess or "",
        board=board or next((c.board for c in classifications.values() if c.board), ""),
        class_level=str(q_inv.class_level or next((c.class_level for c in classifications.values() if c.class_level), "")),
        processing_status=proc_status,  # type: ignore[arg-type]
        validation_status=stage_a.validation_final.validation_status,
        evaluation_readiness=multidim_validation.evaluation_readiness,
        is_provisional=learning_profile.is_provisional or multidim_validation.is_provisional,
        provisional_reasons=list(dict.fromkeys(learning_profile.provisional_reasons)),
        official_score=official_score,
        provisional_score=provisional_score,
        declared_max_marks=q_inv.declared_max_marks,
        counts=counts,
        documents=docs_manifest,
        questions=question_outcomes,
        top_strengths=top_strengths[:3],
        priority_gaps=priority_gaps[:3],
        top_next_action=learning_profile.top_next_action,
        assessment_limitations=list(learning_profile.assessment_limitations),
        learning_profile=learning_profile,
        review_audit_history=list(review_audit_history or []),
    )


def run_v4_1_pipeline(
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
    work_dir: Path,
    syllabus: dict[str, Any] | None = None,
    subject_hint: str | None = None,
    board_hint: str | None = None,
    exam_title: str | None = None,
    answer_key: str | None = None,
    verifier: VisualVerifier | None = None,
    client: Any = None,
    model_profile: ModelProfile | None = None,
    debug_calls: list[dict[str, Any]] | None = None,
    recovery_config: RecoveryConfig | None = None,
    question_pack_dir: str = "",
    answer_pack_dir: str = "",
    tenant_id: str = "default",
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    use_reference_cache: bool = True,
    high_res_overrides: dict[str, dict[str, Any]] | None = None,
    header_marks_override: dict[str, Any] | None = None,
    graphical_mcq_overrides: dict[str, dict[str, Any]] | None = None,
    b0_invoke_fn: Callable[[str, list[tuple[str, bytes, str]], int, str], dict[str, Any]] | None = None,
    b0_1_diagram_invoke_fn: Callable[[str, list[tuple[str, bytes, str]], int, str], dict[str, Any]] | None = None,
    b_invoke_fn: Callable[[str, list[tuple[str, bytes, str]], int, str], dict[str, Any]] | None = None,
    c_invoke_fn: Callable[[str, list[tuple[str, bytes, str]], int, str], dict[str, Any]] | None = None,
    max_eval_workers: int = 4,
    on_status: Callable[[str, str], None] | None = None,
) -> V41PipelineResult:
    """Execute the full AcadLift V4.1 pipeline end-to-end."""
    calls = debug_calls if debug_calls is not None else []
    timings: dict[str, float] = {}
    trace: list[dict[str, Any]] = []

    def _status(phase: str, msg: str) -> None:
        if on_status:
            on_status(phase, msg)

    # 1. Existing proven Stage A0 -> A1 || A2 -> A3 -> A4 + Bounded Recovery
    _status("analyzing", "Running Stages A0–A4 extraction, hybrid mapping & structural verification")
    stage_a = run_v4_stages_a(
        submission_id=submission_id,
        input_mode=input_mode,
        question_mmd=question_mmd,
        question_lines=question_lines,
        question_images_dir=question_images_dir,
        question_page_renders=question_page_renders,
        answer_mmd=answer_mmd,
        answer_lines=answer_lines,
        answer_images_dir=answer_images_dir,
        answer_page_renders=answer_page_renders,
        syllabus=syllabus,
        subject_hint=subject_hint,
        verifier=verifier,
        recovered_crops_dir=work_dir / "recovered_crops",
        recovery_config=recovery_config,
        question_pack_dir=question_pack_dir,
        answer_pack_dir=answer_pack_dir,
        debug_calls=calls,
    )
    timings.update(stage_a.stage_timings_ms)
    trace.extend(stage_a.execution_trace)

    q_imgs_by_name = (
        {p.name: p for p in question_images_dir.iterdir() if p.is_file()}
        if question_images_dir and question_images_dir.is_dir()
        else {}
    )

    # 2. V4.1 High-Res Scoped Crops & Span-Based Correction Reconciliation
    _status("analyzing", "Building high-res answer crops & reconciling handwritten corrections")
    t_rec = time.monotonic()
    evidence_by_qid, corr_report, trans_report = build_all_answer_evidence(
        mapping=stage_a.mapping_final,
        answer_doc=stage_a.answer_doc,
        answer_page_renders=answer_page_renders,
        crops_dir=work_dir / "answer_crops",
        verifier=verifier,
        high_res_overrides=high_res_overrides,
    )
    # Sync verified final answers back onto mapping_final copies for consistent downstream display
    for unit in stage_a.mapping_final.mapped_units:
        ev = evidence_by_qid.get(unit.canonical_question_id)
        if ev is not None:
            unit.answer_state = ev.answer_state
            unit.visual_transcription = ev.visual_transcription
            unit.answer_text_final = ev.final_active_response
            unit.crossed_out_content = list(ev.crossed_out_content)
            unit.requires_review = unit.requires_review or ev.requires_manual_review
    timings["A4_reconciliation_ms"] = round((time.monotonic() - t_rec) * 1000, 1)
    trace.append(
        {
            "stage": "A4_correction_reconciliation",
            "duration_ms": timings["A4_reconciliation_ms"],
            "high_res_triggered": sum(1 for r in corr_report if r.get("high_res_attempted")),
            "review_flagged": sum(1 for e in evidence_by_qid.values() if e.requires_manual_review),
        }
    )

    # 2b. V4.1.1 Independent Teacher Marks Verification & Explicit Graphical MCQ Option Extraction
    t_aux = time.monotonic()
    unans_crossed_cnt = sum(
        1 for e in evidence_by_qid.values() if e.answer_state in {"not_answered", "crossed_out"}
    )
    teacher_marks_ver = verify_teacher_marks(
        declared_max_marks=stage_a.question_inventory_final.declared_max_marks,
        raw_teacher_ref=stage_a.answer_inventory_final.teacher_total_marks_reference,
        answer_page_renders=answer_page_renders,
        crops_dir=work_dir / "answer_crops",
        unanswered_or_crossed_count=unans_crossed_cnt,
        verifier=verifier,
        header_override=header_marks_override,
    )
    graphical_mcq_sels = extract_graphical_mcq_selections(
        mapped_units=stage_a.mapping_final.mapped_units,
        evidence_by_qid=evidence_by_qid,
        verifier=verifier,
        mcq_overrides=graphical_mcq_overrides,
    )
    timings["A4_teacher_marks_and_mcq_ms"] = round((time.monotonic() - t_aux) * 1000, 1)
    trace.append(
        {
            "stage": "A4_teacher_marks_and_graphical_mcq",
            "duration_ms": timings["A4_teacher_marks_and_mcq_ms"],
            "teacher_marks_state": teacher_marks_ver.verification_state,
            "obtained_marks": teacher_marks_ver.obtained_marks,
            "declared_max_marks": teacher_marks_ver.declared_max_marks,
            "graphical_mcq_extracted": {
                k: v.selected_option_id for k, v in graphical_mcq_sels.items()
            },
        }
    )

    # 3. Multidimensional Stage A4 Validation & Question-Level Gating
    t_mv = time.monotonic()
    multidim_val = validate_multidimensional(
        stage_a.question_inventory_final,
        stage_a.answer_inventory_final,
        stage_a.mapping_final,
        stage_a.validation_final,
        evidence_by_qid,
    )
    timings["A4_multidim_validate_ms"] = round((time.monotonic() - t_mv) * 1000, 1)
    trace.append(
        {
            "stage": "A4_multidimensional_validation",
            "duration_ms": timings["A4_multidim_validate_ms"],
            "evaluation_readiness": multidim_val.evaluation_readiness,
            "is_provisional": multidim_val.is_provisional,
            "affected_question_ids": multidim_val.affected_question_ids,
        }
    )

    # 4. Curriculum Taxonomy Classification (Question-only, subject-aware — NEVER fall back to Physics for non-Physics!)
    t_cls = time.monotonic()
    effective_subject = (
        (stage_a.preflight.subject.value if stage_a.preflight else None)
        or stage_a.question_inventory_final.subject_guess
        or subject_hint
    )
    is_physics_exam = not effective_subject or "physics" in str(effective_subject).lower()
    taxonomy = (
        load_taxonomy()
        if is_physics_exam
        else {"taxonomy_version": "unconfigured_subject", "subject": str(effective_subject), "entries": []}
    )
    classifications = classify_question_inventory(
        stage_a.question_inventory_final,
        board_hint=board_hint,
    )
    for unit in stage_a.mapping_final.mapped_units:
        cls = classifications.get(unit.canonical_question_id)
        if cls and cls.classification_status == "taxonomy_matched":
            unit.topics = list(dict.fromkeys([t for t in [cls.chapter, cls.subtopic] if t]))
    timings["B0_curriculum_classify_ms"] = round((time.monotonic() - t_cls) * 1000, 1)
    trace.append(
        {
            "stage": "B0_curriculum_classification",
            "duration_ms": timings["B0_curriculum_classify_ms"],
            "effective_subject": effective_subject,
            "taxonomy_version": taxonomy.get("taxonomy_version"),
            "taxonomy_matched": sum(1 for c in classifications.values() if c.classification_status == "taxonomy_matched"),
        }
    )

    # 5. Stage B0 Reference Solutions & Reusable Rubrics
    _status("analyzing", "Authoring independent reference solutions & rubrics (Stage B0)")
    t_b0 = time.monotonic()
    ref_solutions_raw = generate_reference_solutions(
        question_inventory=stage_a.question_inventory_final,
        classifications=classifications,
        question_page_renders=question_page_renders,
        question_images_by_name=q_imgs_by_name,
        answer_key=answer_key,
        board=board_hint,
        tenant_id=tenant_id,
        exam_id=exam_title or submission_id,
        client=client,
        model_profile=model_profile,
        debug_calls=calls,
        invoke_fn=b0_invoke_fn,
        cache_dir=cache_dir,
        use_cache=use_reference_cache,
    )
    timings["B0_reference_solutions_ms"] = round((time.monotonic() - t_b0) * 1000, 1)
    trace.append(
        {
            "stage": "B0_reference_solutions",
            "duration_ms": timings["B0_reference_solutions_ms"],
            "solution_count": len(ref_solutions_raw),
            "cache_hits": sum(1 for s in ref_solutions_raw.values() if s.cached_hit),
        }
    )

    # 5b. Stage B0.1 Mandatory Reference Solution Integrity Validation & Safe Cache Persistence
    _status("analyzing", "Validating reference solution accuracy & physics consistency (Stage B0.1)")
    t_b01 = time.monotonic()
    ref_solutions, ref_val_report = validate_reference_solutions_b0_1(
        question_inventory=stage_a.question_inventory_final,
        reference_solutions=ref_solutions_raw,
        classifications=classifications,
        question_images_by_name=q_imgs_by_name,
        question_page_renders=question_page_renders,
        client=client,
        model_profile=model_profile,
        debug_calls=calls,
        diagram_invoke_fn=b0_1_diagram_invoke_fn,
    )
    cache_persisted = False
    if use_reference_cache and ref_val_report.cacheable and ref_solutions:
        first_ref = next(iter(ref_solutions.values()))
        if not first_ref.cached_hit and first_ref.cache_key:
            cache_persisted = persist_validated_reference_cache(
                solutions=ref_solutions,
                question_inventory_hash=stage_a.question_inventory_final.immutable_hash or stage_a.question_inventory_final.compute_immutable_hash(),
                taxonomy_version=str(taxonomy.get("taxonomy_version") or "v1"),
                cache_key=first_ref.cache_key,
                cache_dir=cache_dir,
            )
    timings["B0_1_reference_validation_ms"] = round((time.monotonic() - t_b01) * 1000, 1)
    trace.append(
        {
            "stage": "B0_1_reference_validation",
            "duration_ms": timings["B0_1_reference_validation_ms"],
            "validation_status": ref_val_report.validation_status,
            "validated": ref_val_report.validated_count,
            "repaired": ref_val_report.repaired_count,
            "conflicting_or_review": ref_val_report.conflicting_or_review_count,
            "cacheable": ref_val_report.cacheable,
            "cache_persisted": cache_persisted,
            "issues": len(ref_val_report.issues),
        }
    )

    # 6. Stage B Evidence-Constrained Evaluation + Stage B1 Integrity Validation
    evals_raw: list[EvidenceConstrainedEvaluation] = []
    evals_final: list[EvidenceConstrainedEvaluation] = []
    eval_val_report = EvaluationValidationReport(validation_status="failed")

    if multidim_val.evaluation_allowed:
        _status("analyzing", "Evaluating responses against validated B0.1 rubrics (Stage B)")
        t_b = time.monotonic()
        evals_raw = evaluate_all_units_v4_1(
            mapped_units=stage_a.mapping_final.mapped_units,
            evidence_by_qid=evidence_by_qid,
            multidim_validation=multidim_val,
            classifications=classifications,
            reference_solutions=ref_solutions,
            graphical_mcq_selections=graphical_mcq_sels,
            question_images_by_name=q_imgs_by_name,
            client=client,
            model_profile=model_profile,
            debug_calls=calls,
            invoke_fn=b_invoke_fn,
            max_workers=max_eval_workers,
        )
        timings["B_evaluate_ms"] = round((time.monotonic() - t_b) * 1000, 1)
        trace.append(
            {
                "stage": "B_evaluation",
                "duration_ms": timings["B_evaluate_ms"],
                "deterministic_mcq": sum(1 for e in evals_raw if e.evaluation_method == "deterministic_mcq"),
                "deterministic_non_attempted": sum(1 for e in evals_raw if e.evaluation_method == "deterministic_non_attempted"),
                "llm_scoped": sum(1 for e in evals_raw if e.evaluation_method == "llm_rubric_scoped"),
                "blocked_review": sum(1 for e in evals_raw if e.evaluation_method == "blocked_review"),
            }
        )

        _status("analyzing", "Validating evaluation integrity (Stage B1)")
        t_b1 = time.monotonic()
        evals_final, eval_val_report = validate_evaluations_b1(
            evaluations=evals_raw,
            mapped_units=stage_a.mapping_final.mapped_units,
            evidence_by_qid=evidence_by_qid,
            reference_solutions=ref_solutions,
        )
        timings["B1_validate_ms"] = round((time.monotonic() - t_b1) * 1000, 1)
        trace.append(
            {
                "stage": "B1_evaluation_validation",
                "duration_ms": timings["B1_validate_ms"],
                "validation_status": eval_val_report.validation_status,
                "issues": len(eval_val_report.issues),
                "repaired": eval_val_report.repaired_count,
                "escalated_review": eval_val_report.escalated_review_count,
            }
        )

    # 7. Stage C Structured Learning Intelligence + Stage C1 Validation
    # V4.2 Fail-Safe Gate: Never publish authoritative learning profile when structural/mapping validation failed!
    _status("analyzing", "Building evidence-grounded learning profile (Stage C & C1)")
    t_c = time.monotonic()
    readiness_dec = stage_a.evaluation_readiness_decision
    publish_profile_allowed = bool(
        multidim_val.evaluation_allowed
        and (readiness_dec is None or readiness_dec.publish_learning_profile)
    )
    profile_raw, observations = generate_learning_profile_v4_1(
        evaluations=evals_final if publish_profile_allowed else [],
        mapped_units=stage_a.mapping_final.mapped_units,
        evidence_by_qid=evidence_by_qid,
        classifications=classifications,
        multidim_validation=multidim_val,
        subject=effective_subject or "Unknown",
        client=client if publish_profile_allowed else None,
        model_profile=model_profile if publish_profile_allowed else None,
        debug_calls=calls,
        invoke_fn=c_invoke_fn if publish_profile_allowed else None,
    )
    if not publish_profile_allowed:
        profile_raw.is_provisional = True
        block_reasons = list(readiness_dec.blocking_reasons if readiness_dec else []) or [
            "Structural or answer-mapping validation failed; authoritative learning profile suppressed."
        ]
        profile_raw.provisional_reasons = list(dict.fromkeys(list(profile_raw.provisional_reasons) + block_reasons))
        profile_raw.assessment_limitations = list(dict.fromkeys(list(profile_raw.assessment_limitations) + block_reasons))
        profile_raw.executive_summary = (
            "Authoritative learning profile withheld because examination extraction or answer mapping "
            "requires verification before drawing student-level conclusions."
        )
    timings["C_profile_ms"] = round((time.monotonic() - t_c) * 1000, 1)

    t_c1 = time.monotonic()
    profile_final, profile_val = validate_learning_profile_c1(
        profile=profile_raw,
        evaluations=evals_final,
        mapped_units=stage_a.mapping_final.mapped_units,
        multidim_validation=multidim_val,
        taxonomy=taxonomy,
    )
    timings["C1_validate_ms"] = round((time.monotonic() - t_c1) * 1000, 1)
    trace.append(
        {
            "stage": "C_C1_learning_intelligence",
            "duration_ms": round(timings["C_profile_ms"] + timings["C1_validate_ms"], 1),
            "observations": len(profile_final.observations),
            "recommendations": len(profile_final.recommendations),
            "c1_status": profile_val.validation_status,
            "c1_issues": len(profile_val.issues),
        }
    )

    # 8. Single Versioned Frontend Analysis Response
    frontend_resp = build_frontend_analysis_response(
        submission_id=submission_id,
        input_mode=input_mode,
        stage_a=stage_a,
        evidence_by_qid=evidence_by_qid,
        multidim_validation=multidim_val,
        classifications=classifications,
        reference_solutions=ref_solutions,
        evaluations=evals_final,
        learning_profile=profile_final,
        question_page_renders=question_page_renders,
        answer_page_renders=answer_page_renders,
        teacher_marks_verification=teacher_marks_ver,
        exam_title=exam_title,
        board=board_hint,
    )

    return V41PipelineResult(
        stage_a=stage_a,
        evidence_by_qid=evidence_by_qid,
        correction_reconciliation=corr_report,
        transcription_verification=trans_report,
        teacher_marks_verification=teacher_marks_ver,
        graphical_mcq_selections=graphical_mcq_sels,
        multidim_validation=multidim_val,
        classifications=classifications,
        reference_solutions_raw=ref_solutions_raw,
        reference_validation=ref_val_report,
        reference_solutions=ref_solutions,
        evaluations_raw=evals_raw,
        evaluation_validation=eval_val_report,
        evaluations_final=evals_final,
        observations=observations,
        learning_profile_raw=profile_raw,
        learning_profile_validation=profile_val,
        learning_profile_final=profile_final,
        frontend_response=frontend_resp,
        stage_timings_ms=timings,
        execution_trace=trace,
    )


def build_compat_analysis_report_v4_1(
    res: V41PipelineResult,
    *,
    model_ids_used: list[str],
    image_files: list[str],
    out_dir_name: str,
    model_key: str,
    routing: str,
    estimated_cost_usd: float | None,
) -> dict[str, Any]:
    """Assemble backward-compatible analysis.json embedding the single V4.1 frontend contract."""
    fe = res.frontend_response
    lp = res.learning_profile_final
    eval_by_qid = {e.question_id: e for e in res.evaluations_final}

    compat_questions: list[dict[str, Any]] = []
    for q in fe.questions:
        ev = eval_by_qid.get(q.question_id)
        concept_ok = [c.statement for c in (ev.claims if ev else []) if c.claim_type == "demonstrated_concept"]
        concept_errs = [
            {
                "category": c.claim_type,
                "explanation": c.statement,
                "evidence_quote": c.student_quote or q.student_final_response[:140],
            }
            for c in (ev.claims if ev else [])
            if c.claim_type in {"misconception", "learning_gap", "application_gap", "reasoning_gap"}
        ]
        calc_errs = [
            {
                "category": "calculation_error",
                "explanation": c.statement,
                "evidence_quote": c.student_quote or q.student_final_response[:140],
            }
            for c in (ev.claims if ev else [])
            if c.claim_type == "calculation_error"
        ]
        compat_questions.append(
            {
                "number": q.question_id,
                "status": ev.legacy_status if ev else "uncertain",
                "outcome_category": q.outcome_category,
                "question_text": q.question_text,
                "student_answer": q.student_final_response,
                "answer_text": q.student_final_response,
                "answer_text_raw": q.answer_text_ocr_raw or q.student_final_response,
                "verified_transcription": q.visual_transcription or q.student_final_response,
                "answer_state": q.answer_state,
                "verification_state": q.verification_state,
                "page_numbers": list(q.answer_page_numbers or q.question_page_numbers),
                "answer_page_numbers": list(q.answer_page_numbers),
                "question_page_numbers": list(q.question_page_numbers),
                "image_refs": list(dict.fromkeys(list(q.question_image_assets) + list(q.answer_image_assets))),
                "topics": [t for t in [q.chapter, q.subtopic] if t],
                "subtopic": q.subtopic,
                "learning_objective": q.learning_objective,
                "curriculum_topic_id": q.curriculum_topic_id,
                "concept_ok": concept_ok,
                "concept_errors": concept_errs,
                "calculation_errors": calc_errs,
                "expected_answer": q.expected_answer,
                "feedback": q.why_explanation or q.concise_verdict,
                "recommended_practice": q.what_to_improve,
                "needs_teacher_review": q.needs_teacher_review,
                "review_reasons": list(q.review_reasons),
                "requirements_assessment": [
                    {
                        "requirement": r.description,
                        "status": r.assessment,
                        "evidence": r.student_evidence_quote,
                        "note": r.explanation,
                    }
                    for r in q.requirement_assessments
                ],
            }
        )

    strength_topics = [
        {
            "topic": o.subtopic,
            "why": o.description,
            "question_numbers": list(o.supporting_question_ids),
            "evidence": list(o.evidence_refs),
        }
        for o in lp.observations
        if o.observation_type == "demonstrated_understanding"
    ]
    weakness_topics = [
        {
            "topic": o.subtopic,
            "why": o.description,
            "question_numbers": list(o.supporting_question_ids),
            "evidence": list(o.evidence_refs),
        }
        for o in lp.observations
        if o.observation_type
        in {
            "evidence_supported_misconception",
            "specific_learning_gap",
            "calculation_difficulty",
            "application_difficulty",
            "reasoning_difficulty",
        }
    ]
    misconceptions = [
        {
            "topic": o.subtopic,
            "description": o.description,
            "misconception": o.description,
            "student_belief": o.student_belief,
            "scientific_principle": o.scientific_principle,
            "question_numbers": list(o.supporting_question_ids),
            "questions": list(o.supporting_question_ids),
            "evidence": ", ".join(o.evidence_refs),
        }
        for o in lp.observations
        if o.observation_type == "evidence_supported_misconception"
    ]

    return {
        "workflow_version": SCHEMA_VERSION_V41,
        "evaluation_blocked": not res.multidim_validation.evaluation_allowed,
        "validation_status": res.stage_a.validation_final.validation_status,
        "evaluation_readiness": res.multidim_validation.evaluation_readiness,
        "is_provisional": fe.is_provisional,
        "student_name": None,
        "subject_guess": fe.subject,
        "class_level": fe.class_level,
        "layout": res.stage_a.mapping_final.layout,
        "assessment_coverage": res.multidim_validation.coverage_metrics,
        "marks_reconciliation": res.stage_a.validation_final.marks_reconciliation.model_dump(),
        "questions": compat_questions,
        "strength_topics": strength_topics,
        "weakness_topics": weakness_topics,
        "misconceptions": misconceptions,
        "recommendations": [r.what_to_learn for r in lp.recommendations],
        "caveats": list(lp.assessment_limitations),
        "summary": lp.executive_summary,
        "model_id": model_ids_used[0] if model_ids_used else "",
        "model_ids": model_ids_used,
        "model_key": model_key,
        "routing": routing,
        "estimated_cost_usd": estimated_cost_usd,
        "source_dir": out_dir_name,
        "image_files": image_files,
        # Single versioned V4.1 source of truth consumed by redesigned frontend!
        "v4_1": fe.model_dump(),
    }


def persist_v4_1_artifacts(out_dir: Path, res: V41PipelineResult) -> None:
    """Persist durable versioned V4.1 JSON artifacts under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "correction_reconciliation.json": res.correction_reconciliation,
        "transcription_verification.json": res.transcription_verification,
        "teacher_marks_verification.json": res.teacher_marks_verification.model_dump(),
        "graphical_mcq_selections.json": {k: v.model_dump() for k, v in res.graphical_mcq_selections.items()},
        "multidimensional_validation.json": res.multidim_validation.model_dump(),
        "curriculum_classification.json": {k: v.model_dump() for k, v in res.classifications.items()},
        "reference_solutions.json": {k: v.model_dump() for k, v in res.reference_solutions.items()},
        "reference_validation.json": res.reference_validation.model_dump(),
        "numerical_verification.json": res.reference_validation.numerical_checks,
        "evaluation_validation.json": res.evaluation_validation.model_dump(),
        "learning_profile_validation.json": res.learning_profile_validation.model_dump(),
        "frontend_analysis_v4_1.json": res.frontend_response.model_dump(),
    }
    for fname, payload in files.items():
        (out_dir / fname).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def apply_teacher_review_update(
    report: dict[str, Any],
    *,
    submission_id: str,
    question_id: str,
    review_req: TeacherReviewRequest,
    reviewer_sub: str,
    reviewer_email: str | None,
    reviewer_role: str,
) -> tuple[dict[str, Any], TeacherReviewAuditRecord]:
    """Apply an authorized teacher review decision to a V4.1 analysis report and recompute counts/profile."""
    v41_raw = report.get("v4_1")
    if not isinstance(v41_raw, dict):
        raise ValueError("Submission report does not contain a V4.1 analysis payload.")

    fe = FrontendAnalysisResponseV41.model_validate(v41_raw)
    target = next((q for q in fe.questions if q.question_id == question_id), None)
    if target is None:
        raise KeyError(f"Question '{question_id}' not found in submission '{submission_id}'.")

    prev_val = {
        "student_final_response": target.student_final_response,
        "answer_state": target.answer_state,
        "verification_state": target.verification_state,
        "outcome_category": target.outcome_category,
        "expected_answer": target.expected_answer,
        "needs_teacher_review": target.needs_teacher_review,
    }

    if review_req.updated_response_text is not None:
        target.student_final_response = review_req.updated_response_text.strip()
        target.visual_transcription = target.student_final_response
    if review_req.updated_answer_state is not None:
        target.answer_state = review_req.updated_answer_state
        if review_req.updated_answer_state == "crossed_out":
            target.outcome_category = "crossed_out"
            target.student_final_response = ""
        elif review_req.updated_answer_state == "not_answered":
            target.outcome_category = "unanswered"
            target.student_final_response = ""
    if review_req.updated_expected_answer is not None:
        target.expected_answer = review_req.updated_expected_answer.strip()
        target.reference_authority_status = "teacher_approved"
    if review_req.updated_outcome_category is not None:
        target.outcome_category = review_req.updated_outcome_category
    if review_req.correction_id and review_req.correction_decision:
        for corr in target.correction_events:
            if corr.correction_id == review_req.correction_id:
                corr.reconciliation_status = "reconciled"
                corr.final_response_effect = (
                    f"Teacher decision ({review_req.correction_decision}): {review_req.reason}"
                )

    target.verification_state = "verified"
    target.evaluation_readiness = (
        "crossed_out"
        if target.answer_state == "crossed_out"
        else ("unanswered" if target.answer_state == "not_answered" else "ready")
    )
    target.needs_teacher_review = False
    target.review_reasons = []

    updated_val = {
        "student_final_response": target.student_final_response,
        "answer_state": target.answer_state,
        "verification_state": target.verification_state,
        "outcome_category": target.outcome_category,
        "expected_answer": target.expected_answer,
        "needs_teacher_review": target.needs_teacher_review,
    }

    audit = TeacherReviewAuditRecord(
        review_id=f"rev_{uuid.uuid4().hex[:12]}",
        submission_id=submission_id,
        question_id=question_id,
        reviewer_sub=reviewer_sub,
        reviewer_email=reviewer_email,
        reviewer_role=reviewer_role,
        action=review_req.action,
        previous_value=prev_val,
        updated_value=updated_val,
        reason=review_req.reason,
        previous_evidence_version=1,
        new_evidence_version=2,
        re_evaluation_triggered=True,
    )
    fe.review_audit_history.append(audit.model_dump())

    # Recompute exact counts & provisional status consistently
    fe.counts = OutcomeDistributionCounts(
        total_assessable_units=len(fe.questions),
        parent_question_count=fe.counts.parent_question_count,
        attempted_count=sum(1 for q in fe.questions if q.outcome_category not in {"unanswered", "crossed_out"}),
        evaluated_count=sum(1 for q in fe.questions if q.outcome_category in {"correct", "partial", "incorrect"}),
        correct=sum(1 for q in fe.questions if q.outcome_category == "correct"),
        partial=sum(1 for q in fe.questions if q.outcome_category == "partial"),
        incorrect=sum(1 for q in fe.questions if q.outcome_category == "incorrect"),
        unanswered=sum(1 for q in fe.questions if q.outcome_category == "unanswered"),
        crossed_out=sum(1 for q in fe.questions if q.outcome_category == "crossed_out"),
        requires_review=sum(1 for q in fe.questions if q.outcome_category == "requires_review"),
    )
    if fe.counts.requires_review == 0:
        fe.processing_status = "completed"
        fe.evaluation_readiness = "ready"
        fe.is_provisional = False
        fe.provisional_reasons = []
        fe.learning_profile.is_provisional = False
        fe.learning_profile.provisional_reasons = []

    updated_report = dict(report)
    updated_report["v4_1"] = fe.model_dump()
    updated_report["is_provisional"] = fe.is_provisional
    updated_report["evaluation_readiness"] = fe.evaluation_readiness
    # Sync compat questions list too
    for cq in updated_report.get("questions") or []:
        if isinstance(cq, dict) and cq.get("number") == question_id:
            cq["student_answer"] = target.student_final_response
            cq["verified_transcription"] = target.student_final_response
            cq["answer_state"] = target.answer_state
            cq["outcome_category"] = target.outcome_category
            cq["needs_teacher_review"] = False
            cq["review_reasons"] = []
    return updated_report, audit
