"""Versioned V4.1 data contracts for AcadLift's evidence-grounded intelligence pipeline.

Extends V4 extraction/mapping schemas with strongly typed, versioned contracts for:
- Verification states separated from execution outcomes (Section 7).
- Structured span-level correction events & crop coordinate transforms (Sections 5 & 6).
- Multidimensional Stage A4 validation & question-level gating (Section 8).
- Immutable student answer evidence records with SHA-256 hashes (Section 9).
- Stage B0 reference solutions, reusable rubrics, and hierarchical curriculum taxonomy (Sections 11 & 12).
- Stage B evidence-constrained question evaluation & Stage B1 integrity validation (Sections 13 & 14).
- Stage C structured learning observations, evidence sufficiency, recommendations & Stage C1 validation (Sections 15–18).
- Single versioned FrontendAnalysisResponseV41 contract (Sections 20–26).
- Authorized Teacher Review audit schema (Section 27).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.analysis.schemas_v4 import (
    AnswerStateV4,
    BoundingBox,
    ConfidenceIndicator,
    SourceRegionV4,
    ValidationIssue,
    utc_now_iso,
)

SCHEMA_VERSION_V41 = "4.1.1"

ReferenceVerificationState = Literal[
    "validated_provisional",
    "teacher_approved",
    "official_marking_scheme",
    "conflicting",
    "review_required",
    "invalid",
]

# ---------------------------------------------------------------------------
# Section 5 & 7 — Verification states, confidence dimensions & correction events
# ---------------------------------------------------------------------------

VerificationState = Literal[
    "not_required",
    "pending",
    "attempted",
    "verified",
    "ambiguous",
    "conflicting_evidence",
    "failed",
    "manual_review_required",
]

CorrectionTypeV41 = Literal[
    "strikethrough",
    "overwriting",
    "caret_insertion",
    "margin_replacement",
    "erasure",
    "cancelled_answer",
    "rewritten_answer",
    "unknown",
]

AuthorType = Literal["student", "teacher", "ambiguous"]

ReconciliationStatus = Literal[
    "reconciled",
    "contradiction",
    "ambiguous",
    "unverified",
]


class TextSpan(BaseModel):
    start: int = 0
    end: int = 0
    excerpt: str = ""


class CropTransformMetadata(BaseModel):
    """Explicit coordinate transform between OCR space, rendered image space, crop, and viewer %."""

    crop_id: str
    document_type: Literal["question_paper", "answer_script", "combined"] = "answer_script"
    page_number: int
    crop_path: str = ""
    crop_role: Literal["answer_region", "line_detail", "margin_correction", "question_region", "masked_answer"] = "answer_region"
    coordinate_convention: str = "top_left_origin_px_to_normalized_pct"
    ocr_page_width: float | None = None
    ocr_page_height: float | None = None
    source_image_width: int = 0
    source_image_height: int = 0
    crop_box_ocr: BoundingBox | None = None
    crop_box_pixels: list[int] = Field(default_factory=list)  # [left, top, right, bottom]
    # [x_pct, y_pct, w_pct, h_pct] in 0..100 for frontend highlight overlay
    normalized_box_pct: list[float] = Field(default_factory=list)
    includes_right_margin: bool = False
    teacher_margin_masked: bool = False
    notes: list[str] = Field(default_factory=list)


class CorrectionEvent(BaseModel):
    """Structured span-scoped handwritten correction record (Section 5.2)."""

    correction_id: str
    answer_id: str
    original_text: str = ""
    replacement_text: str = ""
    correction_type: CorrectionTypeV41 = "unknown"
    original_text_span: TextSpan | None = None
    replacement_text_span: TextSpan | None = None
    original_source_region: SourceRegionV4 | None = None
    replacement_source_region: SourceRegionV4 | None = None
    author_type: AuthorType = "student"
    author_confidence: ConfidenceIndicator = "medium"
    reconciliation_status: ReconciliationStatus = "unverified"
    uncertainty_reason: str = ""
    final_response_effect: str = ""


class ConfidenceDimension(BaseModel):
    level: ConfidenceIndicator = "medium"
    reason: str = ""


class ConfidenceBreakdown(BaseModel):
    """Separate non-statistical confidence indicators with concrete reasons (Section 7)."""

    identifier: ConfidenceDimension = Field(default_factory=ConfidenceDimension)
    transcription: ConfidenceDimension = Field(default_factory=ConfidenceDimension)
    correction_reconciliation: ConfidenceDimension = Field(default_factory=ConfidenceDimension)
    visual_evidence_quality: ConfidenceDimension = Field(default_factory=ConfidenceDimension)
    answer_state: ConfidenceDimension = Field(default_factory=ConfidenceDimension)
    mapping: ConfidenceDimension = Field(default_factory=ConfidenceDimension)


class AnswerEvidenceRecord(BaseModel):
    """Immutable student response evidence record consumed by Stage B (Section 9)."""

    evidence_version: int = 1
    question_id: str
    answer_ids: list[str] = Field(default_factory=list)
    answer_state: AnswerStateV4 = "not_answered"
    answer_text_ocr_raw: str = ""
    answer_text_ocr_normalized: str = ""
    initial_handwritten_text: str = ""
    visual_transcription: str = ""
    final_active_response: str = ""
    crossed_out_content: list[str] = Field(default_factory=list)
    correction_events: list[CorrectionEvent] = Field(default_factory=list)
    verification_state: VerificationState = "not_required"
    confidence_breakdown: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    crop_transforms: list[CropTransformMetadata] = Field(default_factory=list)
    scoped_crop_paths: list[str] = Field(default_factory=list)
    teacher_annotation_isolation_status: Literal[
        "clean_no_annotations",
        "right_margin_masked",
        "overlap_detected_unmasked",
        "not_applicable",
    ] = "not_applicable"
    teacher_annotation_isolation_note: str = ""
    uncertainty_reasons: list[str] = Field(default_factory=list)
    requires_manual_review: bool = False
    answer_evidence_hash: str = ""

    def compute_evidence_hash(self) -> str:
        """Compute deterministic SHA-256 over immutable student response evidence."""
        canonical = {
            "evidence_version": self.evidence_version,
            "question_id": self.question_id,
            "answer_ids": list(self.answer_ids),
            "answer_state": self.answer_state,
            "answer_text_ocr_raw": self.answer_text_ocr_raw,
            "visual_transcription": self.visual_transcription,
            "final_active_response": self.final_active_response,
            "crossed_out_content": list(self.crossed_out_content),
            "correction_events": [
                {
                    "correction_id": c.correction_id,
                    "original_text": c.original_text,
                    "replacement_text": c.replacement_text,
                    "correction_type": c.correction_type,
                    "author_type": c.author_type,
                    "reconciliation_status": c.reconciliation_status,
                }
                for c in self.correction_events
            ],
        }
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def seal(self) -> "AnswerEvidenceRecord":
        self.answer_evidence_hash = self.compute_evidence_hash()
        return self


# ---------------------------------------------------------------------------
# Section 8 — Multidimensional Stage A4 validation & question-level gating
# ---------------------------------------------------------------------------

DimensionValidationState = Literal[
    "passed",
    "passed_with_warnings",
    "review_required",
    "failed",
]

EvaluationReadiness = Literal[
    "ready",
    "partially_ready",
    "blocked",
    "manual_review_required",
]

QuestionReadinessState = Literal[
    "ready",
    "provisional_review_required",
    "blocked_review_required",
    "unanswered",
    "crossed_out",
]


class QuestionValidationOutcome(BaseModel):
    question_id: str
    structural_status: DimensionValidationState = "passed"
    mapping_status: DimensionValidationState = "passed"
    evidence_status: DimensionValidationState = "passed"
    transcription_status: DimensionValidationState = "passed"
    correction_status: DimensionValidationState = "passed"
    answer_state_status: DimensionValidationState = "passed"
    readiness: QuestionReadinessState = "ready"
    verification_state: VerificationState = "not_required"
    reasons: list[str] = Field(default_factory=list)


class MultidimensionalValidationReport(BaseModel):
    """Examination-level and per-question multidimensional A4 report (Section 8)."""

    schema_version: str = SCHEMA_VERSION_V41
    structural_validation: DimensionValidationState = "passed"
    mapping_validation: DimensionValidationState = "passed"
    question_completeness_validation: DimensionValidationState = "passed"
    answer_conservation_validation: DimensionValidationState = "passed"
    evidence_validation: DimensionValidationState = "passed"
    transcription_validation: DimensionValidationState = "passed"
    correction_reconciliation_validation: DimensionValidationState = "passed"
    answer_state_validation: DimensionValidationState = "passed"
    evaluation_readiness: EvaluationReadiness = "ready"
    evaluation_allowed: bool = True
    is_provisional: bool = False
    affected_question_ids: list[str] = Field(default_factory=list)
    question_outcomes: dict[str, QuestionValidationOutcome] = Field(default_factory=dict)
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    coverage_metrics: dict[str, Any] = Field(default_factory=dict)
    validation_timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Section 11 & 12 — Curriculum taxonomy & Stage B0 reference solutions / rubrics
# ---------------------------------------------------------------------------

AuthorityStatus = Literal[
    "teacher_approved",
    "official_marking_scheme",
    "independently_verified",
    "ai_generated_provisional",
    "disputed",
    "unavailable",
]

ClassificationStatus = Literal[
    "taxonomy_matched",
    "provisional_unmapped",
    "uncertain",
]


class CurriculumClassification(BaseModel):
    """Hierarchical curriculum classification grounded in versioned taxonomy (Section 12)."""

    question_id: str
    board: str = ""
    class_level: str = ""
    subject: str = ""
    chapter: str = ""
    topic: str = ""
    subtopic: str = ""
    learning_objective: str = ""
    curriculum_topic_id: str = ""
    supporting_concepts: list[str] = Field(default_factory=list)
    classification_evidence: list[str] = Field(default_factory=list)
    taxonomy_version: str = "icse_class10_physics_v1"
    classification_status: ClassificationStatus = "taxonomy_matched"
    uncertainty_reason: str = ""


class RubricRequirement(BaseModel):
    """Explicit pre-grading rubric requirement generated in Stage B0 (Section 11)."""

    requirement_id: str
    description: str
    expected_learning_objective: str = ""
    expected_concept: str = ""
    marks_weight: float | None = None
    mandatory: bool = True
    requires_calculation: bool = False
    requires_diagram: bool = False


class ReferenceSolutionV41(BaseModel):
    """Independent question-only reference solution & reusable rubric (Section 11)."""

    reference_solution_id: str
    question_id: str
    question_inventory_version: int = 1
    expected_answer: str = ""
    correct_option_id: str | None = None
    required_concepts: list[str] = Field(default_factory=list)
    accepted_alternative_answers: list[str] = Field(default_factory=list)
    required_reasoning: list[str] = Field(default_factory=list)
    expected_calculation: str = ""
    expected_units: list[str] = Field(default_factory=list)
    expected_diagram_components: list[str] = Field(default_factory=list)
    rubric_requirements: list[RubricRequirement] = Field(default_factory=list)
    maximum_marks: float | None = None
    marks_allocation: str = ""
    reference_source: str = "ai_provisional_question_only"
    authority_status: AuthorityStatus = "ai_generated_provisional"
    verification_state: ReferenceVerificationState = "review_required"
    verification_version: str = "b0_1_v4.1.1"
    verification_issues: list[str] = Field(default_factory=list)
    deterministic_check_results: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    rubric_version: str = "rubric_v4.1.1"
    cache_key: str = ""
    cached_hit: bool = False


class ReferenceValidationIssue(BaseModel):
    issue_id: str
    question_id: str
    rule_code: str
    severity: Literal["error", "warning"]
    message: str
    repaired: bool = False
    repair_note: str = ""


class ReferenceValidationReport(BaseModel):
    """Stage B0.1 mandatory reference solution integrity validation report."""

    schema_version: str = SCHEMA_VERSION_V41
    validation_status: Literal["passed", "passed_after_repair", "review_required", "failed"] = "passed"
    total_references: int = 0
    validated_count: int = 0
    repaired_count: int = 0
    conflicting_or_review_count: int = 0
    cacheable: bool = False
    issues: list[ReferenceValidationIssue] = Field(default_factory=list)
    per_question_state: dict[str, ReferenceVerificationState] = Field(default_factory=dict)
    numerical_checks: list[dict[str, Any]] = Field(default_factory=list)
    validation_timestamp: str = Field(default_factory=utc_now_iso)


class TeacherMarksVerificationRecord(BaseModel):
    """Independent verification record separating declared max marks from obtained marks."""

    declared_max_marks: float | None = None
    declared_max_marks_source: str = ""
    declared_max_marks_verified: bool = False

    obtained_marks: float | None = None
    obtained_marks_source: str = ""
    obtained_marks_raw: str = ""
    obtained_marks_verified: bool = False

    verification_state: Literal["verified", "unavailable", "ambiguous", "rejected_full_marks_confusion"] = "unavailable"
    notes: list[str] = Field(default_factory=list)


class GraphicalMCQSelectionRecord(BaseModel):
    """Explicit MCQ option extraction independent of prose transcription."""

    question_id: str
    selected_option_id: str | None = None
    extraction_method: Literal[
        "written_label",
        "drawn_option_match",
        "ticked_or_circled",
        "ocr_and_visual_combined",
        "ambiguous_or_insufficient",
        "unanswered",
    ] = "ambiguous_or_insufficient"
    has_written_label: bool = False
    has_drawn_option: bool = False
    has_tick_or_circle: bool = False
    has_crossed_out_option: bool = False
    candidate_options: list[str] = Field(default_factory=list)
    evidence_sources: list[str] = Field(default_factory=list)
    uncertainty_reason: str = ""


# ---------------------------------------------------------------------------
# Section 13 & 14 — Stage B evidence-constrained evaluation & Stage B1 validation
# ---------------------------------------------------------------------------

DimensionRating = Literal[
    "strong",
    "adequate",
    "partial",
    "incorrect",
    "missing",
    "uncertain",
    "not_applicable",
]

RequirementStateV41 = Literal[
    "met",
    "partially_met",
    "not_met",
    "not_assessable",
    "uncertain",
    "not_applicable",
]

MCQSelectionStatus = Literal[
    "correct_selection",
    "incorrect_selection",
    "multiple_conflicting_selections",
    "cancelled_selection",
    "unreadable_selection",
    "unanswered",
    "uncertain_answer_key",
    "not_applicable",
]

MarksStateV41 = Literal[
    "qualitative_only",
    "provisional_graded",
    "authoritative_graded",
    "grading_unavailable",
    "evaluation_blocked",
    "teacher_review_required",
]

OutcomeCategoryV41 = Literal[
    "correct",
    "partial",
    "incorrect",
    "unanswered",
    "crossed_out",
    "requires_review",
]


class AssessmentDimensions(BaseModel):
    response_correctness: DimensionRating = "not_applicable"
    conceptual_correctness: DimensionRating = "not_applicable"
    answer_completeness: DimensionRating = "not_applicable"
    reasoning_quality: DimensionRating = "not_applicable"
    application_ability: DimensionRating = "not_applicable"
    calculation_correctness: DimensionRating = "not_applicable"
    terminology_precision: DimensionRating = "not_applicable"
    presentation_quality: DimensionRating = "not_applicable"
    diagram_correctness: DimensionRating = "not_applicable"
    evidence_sufficiency: Literal[
        "none", "limited", "moderate", "stronger_repeated", "conflicting"
    ] = "limited"


class RequirementAssessmentV41(BaseModel):
    requirement_id: str
    description: str = ""
    expected_learning_objective: str = ""
    expected_concept: str = ""
    student_evidence_refs: list[str] = Field(default_factory=list)
    student_evidence_quote: str = ""
    assessment: RequirementStateV41 = "not_assessable"
    explanation: str = ""
    missing_component: str = ""
    error_category: str = "none"
    needs_review: bool = False


class EvidenceClaim(BaseModel):
    """Explicitly grounded educational claim with evidence ref & inference tag (Section 14)."""

    claim_id: str
    claim_type: Literal[
        "demonstrated_concept",
        "learning_gap",
        "misconception",
        "calculation_error",
        "application_gap",
        "reasoning_gap",
        "diagram_finding",
        "presentation_note",
    ]
    statement: str
    evidence_refs: list[str] = Field(default_factory=list)
    student_quote: str = ""
    is_inference: bool = False
    inference_basis: str = ""
    confidence: ConfidenceIndicator = "medium"


class ReverificationRequest(BaseModel):
    requested: bool = False
    reason: str = ""
    suspected_span: str = ""


class EvidenceConstrainedEvaluation(BaseModel):
    """Stage B output referencing immutable student evidence (Sections 9 & 13)."""

    schema_version: str = SCHEMA_VERSION_V41
    question_id: str
    reference_solution_id: str = ""
    curriculum_topic_id: str = ""
    answer_evidence_hash: str = ""
    evidence_version: int = 1
    evaluation_method: Literal["deterministic_mcq", "deterministic_non_attempted", "llm_rubric_scoped", "blocked_review"] = "llm_rubric_scoped"

    # Immutable student evidence populated by application code (NEVER overwritten by LLM)
    student_answer_state: AnswerStateV4 = "not_answered"
    student_final_response: str = ""
    student_selected_option: str | None = None
    expected_option: str | None = None
    mcq_selection_status: MCQSelectionStatus = "not_applicable"

    # Outcome & transparent aggregation
    outcome_category: OutcomeCategoryV41 = "requires_review"
    legacy_status: Literal["strong", "partial", "weak", "uncertain"] = "uncertain"
    marks_state: MarksStateV41 = "qualitative_only"
    provisional_marks_awarded: float | None = None
    maximum_marks: float | None = None
    marks_allocation_status: str = "unknown"

    dimensions: AssessmentDimensions = Field(default_factory=AssessmentDimensions)
    requirement_assessments: list[RequirementAssessmentV41] = Field(default_factory=list)
    claims: list[EvidenceClaim] = Field(default_factory=list)

    # Concise student-facing explanations (non-repetitive)
    concise_verdict: str = ""
    why_explanation: str = ""
    what_to_improve: str = ""
    expected_answer_summary: str = ""

    # Evidence isolation & review flags
    scoped_image_paths: list[str] = Field(default_factory=list)
    teacher_annotation_isolation_status: str = "not_applicable"
    needs_teacher_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    reverification_request: ReverificationRequest | None = None
    validation_passed: bool = False


class EvaluationIntegrityIssue(BaseModel):
    issue_id: str
    question_id: str
    rule_code: str
    severity: Literal["error", "warning"]
    message: str
    affected_claim_id: str | None = None
    repair_action: str = ""
    repaired: bool = False


class EvaluationValidationReport(BaseModel):
    """Stage B1 mandatory integrity validation output (Section 14)."""

    schema_version: str = SCHEMA_VERSION_V41
    validation_status: Literal["passed", "passed_after_repair", "review_required", "failed"] = "passed"
    total_evaluated: int = 0
    passed_count: int = 0
    repaired_count: int = 0
    escalated_review_count: int = 0
    issues: list[EvaluationIntegrityIssue] = Field(default_factory=list)
    repair_history: list[dict[str, Any]] = Field(default_factory=list)
    per_question_status: dict[str, str] = Field(default_factory=dict)
    validation_timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Sections 15–18 — Stage C structured learning intelligence & Stage C1 validation
# ---------------------------------------------------------------------------

ObservationTypeV41 = Literal[
    "demonstrated_understanding",
    "emerging_understanding",
    "specific_learning_gap",
    "evidence_supported_misconception",
    "calculation_difficulty",
    "application_difficulty",
    "reasoning_difficulty",
    "presentation_issue",
    "unassessed_learning_objective",
    "uncertain_finding_review_required",
]

EvidenceSufficiencyV41 = Literal[
    "none",
    "limited",
    "moderate",
    "stronger_repeated",
    "conflicting",
]


class StructuredLearningObservation(BaseModel):
    """Evidence-grounded observation (Section 15)."""

    observation_id: str
    curriculum_topic_id: str
    chapter: str
    topic: str
    subtopic: str
    learning_objective: str
    observation_type: ObservationTypeV41
    description: str
    evidence_refs: list[str] = Field(default_factory=list)
    supporting_question_ids: list[str] = Field(default_factory=list)
    conflicting_question_ids: list[str] = Field(default_factory=list)
    evidence_sufficiency: EvidenceSufficiencyV41 = "limited"
    inference_strength: Literal["direct_evidence", "supported_inference", "possible_inference", "unassessed"] = "direct_evidence"
    validation_status: Literal["validated", "provisional", "rejected"] = "validated"
    recommended_action: str = ""
    # Extra structured fields for misconception cards
    student_belief: str = ""
    scientific_principle: str = ""


class ActionableRecommendation(BaseModel):
    """Specific learning-objective recommendation with optional inline self-check (Section 17)."""

    recommendation_id: str
    related_observation_ids: list[str] = Field(default_factory=list)
    learning_objective: str
    subtopic: str = ""
    priority: Literal["high", "medium", "diagnostic"] = "high"
    what_to_learn: str
    why_it_matters: str
    recommended_activity: str
    expected_learning_outcome: str
    suggested_practice_type: Literal[
        "conceptual_review",
        "worked_example",
        "application_practice",
        "calculation_drill",
        "diagram_practice",
        "diagnostic_check",
    ] = "conceptual_review"
    supporting_question_ids: list[str] = Field(default_factory=list)
    self_check_question: str = ""
    self_check_hint: str = ""


class TopicSubtopicEntry(BaseModel):
    curriculum_topic_id: str
    topic: str
    subtopic: str
    learning_objective: str
    status: Literal[
        "demonstrated",
        "correct_selection_only",
        "emerging",
        "needs_practice",
        "misconception",
        "not_assessed",
        "needs_review",
        "mixed",
    ]
    evidence_sufficiency: EvidenceSufficiencyV41 = "limited"
    supporting_question_ids: list[str] = Field(default_factory=list)
    summary: str = ""


class TopicLearningMapChapter(BaseModel):
    chapter: str
    subtopics: list[TopicSubtopicEntry] = Field(default_factory=list)


class LearningProfileV41(BaseModel):
    """Validated Stage C learning intelligence profile (Sections 15–18)."""

    schema_version: str = SCHEMA_VERSION_V41
    is_provisional: bool = False
    provisional_reasons: list[str] = Field(default_factory=list)
    executive_summary: str = ""
    top_next_action: str = ""
    observations: list[StructuredLearningObservation] = Field(default_factory=list)
    topic_learning_map: list[TopicLearningMapChapter] = Field(default_factory=list)
    recommendations: list[ActionableRecommendation] = Field(default_factory=list)
    assessment_limitations: list[str] = Field(default_factory=list)
    # Historical longitudinal hook (Section 16 — populated when multi-exam data exists)
    longitudinal_context: dict[str, Any] = Field(
        default_factory=lambda: {"exam_count": 1, "trend_available": False, "note": "Single examination snapshot."}
    )


class LearningProfileValidationIssue(BaseModel):
    rule_code: str
    severity: Literal["error", "warning"]
    message: str
    affected_id: str = ""
    repaired: bool = False


class LearningProfileValidationReport(BaseModel):
    """Stage C1 validation output (Section 18)."""

    schema_version: str = SCHEMA_VERSION_V41
    validation_status: Literal["passed", "passed_after_repair", "provisional", "failed"] = "passed"
    total_observations_in: int = 0
    validated_observations_out: int = 0
    rejected_observations: int = 0
    total_recommendations_out: int = 0
    issues: list[LearningProfileValidationIssue] = Field(default_factory=list)
    validation_timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Sections 20–26 — Versioned single source-of-truth frontend analysis contract
# ---------------------------------------------------------------------------


class EvidenceHighlightRegion(BaseModel):
    region_id: str
    document_type: Literal["answer_script", "question_paper", "combined"] = "answer_script"
    page_number: int
    # Normalized 0..100 coordinates [x_pct, y_pct, w_pct, h_pct] (empty if unavailable — NEVER fabricated!)
    normalized_box_pct: list[float] = Field(default_factory=list)
    has_exact_box: bool = False
    label: str = ""
    crop_file: str = ""


class QuestionOutcomeV41(BaseModel):
    question_id: str
    parent_question_id: str | None = None
    original_label: str
    question_type: str
    question_text: str
    shared_context: str = ""
    options: list[dict[str, Any]] = Field(default_factory=list)
    max_marks: float | None = None
    parent_max_marks: float | None = None
    marks_allocation_status: str = "unknown"

    # Curriculum
    chapter: str = ""
    topic: str = ""
    subtopic: str = ""
    learning_objective: str = ""
    curriculum_topic_id: str = ""

    # Authoritative single-source outcome & state
    outcome_category: OutcomeCategoryV41
    answer_state: AnswerStateV4
    verification_state: VerificationState
    evaluation_readiness: QuestionReadinessState
    marks_state: MarksStateV41
    provisional_marks_awarded: float | None = None
    needs_teacher_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    # Student evidence vs Expected answer
    student_final_response: str = ""
    student_selected_option: str | None = None
    expected_option: str | None = None
    mcq_selection_status: MCQSelectionStatus = "not_applicable"
    expected_answer: str = ""
    reference_authority_status: AuthorityStatus = "ai_generated_provisional"

    # Non-repetitive concise assessment
    concise_verdict: str = ""
    why_explanation: str = ""
    what_to_improve: str = ""
    dimensions: AssessmentDimensions = Field(default_factory=AssessmentDimensions)
    requirement_assessments: list[RequirementAssessmentV41] = Field(default_factory=list)

    # Provenance & Viewer Navigation (NEVER fabricated)
    answer_page_numbers: list[int] = Field(default_factory=list)
    question_page_numbers: list[int] = Field(default_factory=list)
    answer_evidence_regions: list[EvidenceHighlightRegion] = Field(default_factory=list)
    question_evidence_regions: list[EvidenceHighlightRegion] = Field(default_factory=list)
    question_image_assets: list[str] = Field(default_factory=list)
    answer_image_assets: list[str] = Field(default_factory=list)

    # Collapsible technical & correction details (hidden by default for students)
    answer_text_ocr_raw: str = ""
    visual_transcription: str = ""
    crossed_out_content: list[str] = Field(default_factory=list)
    correction_events: list[CorrectionEvent] = Field(default_factory=list)
    answer_evidence_hash: str = ""


class OutcomeDistributionCounts(BaseModel):
    total_assessable_units: int = 0
    parent_question_count: int = 0
    attempted_count: int = 0
    evaluated_count: int = 0
    correct: int = 0
    partial: int = 0
    incorrect: int = 0
    unanswered: int = 0
    crossed_out: int = 0
    requires_review: int = 0


class DocumentAssetManifest(BaseModel):
    answer_pages: list[dict[str, Any]] = Field(default_factory=list)  # [{page_number, file, width, height}]
    question_pages: list[dict[str, Any]] = Field(default_factory=list)
    input_mode: str = "separate"


class FrontendAnalysisResponseV41(BaseModel):
    """Single versioned source of truth consumed by Overview, Answers, Insights, and Viewer."""

    analysis_version: str = SCHEMA_VERSION_V41
    submission_id: str = ""
    exam_title: str = ""
    subject: str = ""
    board: str = ""
    class_level: str = ""
    processing_status: Literal["completed", "manual_review_required", "blocked"] = "completed"
    validation_status: str = "passed"
    evaluation_readiness: EvaluationReadiness = "ready"
    is_provisional: bool = False
    provisional_reasons: list[str] = Field(default_factory=list)

    # Official teacher score vs AI provisional score (strictly separated)
    official_score: dict[str, Any] | None = None
    provisional_score: dict[str, Any] | None = None
    declared_max_marks: float | None = None

    counts: OutcomeDistributionCounts = Field(default_factory=OutcomeDistributionCounts)
    documents: DocumentAssetManifest = Field(default_factory=DocumentAssetManifest)
    questions: list[QuestionOutcomeV41] = Field(default_factory=list)

    # Overview highlights (derived strictly from validated Stage C observations)
    top_strengths: list[StructuredLearningObservation] = Field(default_factory=list)
    priority_gaps: list[StructuredLearningObservation] = Field(default_factory=list)
    top_next_action: str = ""
    assessment_limitations: list[str] = Field(default_factory=list)

    # Insights tab payload
    learning_profile: LearningProfileV41 = Field(default_factory=LearningProfileV41)
    review_audit_history: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Section 27 — Authorized Teacher Review schema
# ---------------------------------------------------------------------------


class TeacherReviewRequest(BaseModel):
    action: Literal[
        "confirm_transcription",
        "correct_transcription",
        "resolve_correction_event",
        "confirm_answer_state",
        "approve_reference_solution",
        "resolve_evaluation_uncertainty",
    ]
    updated_response_text: str | None = None
    updated_answer_state: AnswerStateV4 | None = None
    updated_expected_answer: str | None = None
    updated_outcome_category: OutcomeCategoryV41 | None = None
    correction_id: str | None = None
    correction_decision: Literal["confirm_replacement", "reject_replacement"] | None = None
    reason: str = Field(..., min_length=3, max_length=1000)


class TeacherReviewAuditRecord(BaseModel):
    review_id: str
    submission_id: str
    question_id: str
    reviewer_sub: str
    reviewer_email: str | None = None
    reviewer_role: str
    timestamp: str = Field(default_factory=utc_now_iso)
    action: str
    previous_value: dict[str, Any] = Field(default_factory=dict)
    updated_value: dict[str, Any] = Field(default_factory=dict)
    reason: str
    previous_evidence_version: int = 1
    new_evidence_version: int = 2
    re_evaluation_triggered: bool = True
