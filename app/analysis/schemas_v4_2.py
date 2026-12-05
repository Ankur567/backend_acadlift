"""Versioned data contracts for AcadLift V4.2 Phase 1.

Universal Examination Structure Recognition, Mathematical Answer Segmentation,
Evidence-Preserving Split/Merge Revisions, Adaptive Verification Budgeting,
and Fail-Safe Evaluation Readiness Gating.

All models are strictly backward-compatible extensions alongside V4 (`schemas_v4.py`)
and V4.1 (`schemas_v4_1.py`).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.analysis.schemas_v4 import SourceRegionV4

SCHEMA_VERSION_V42 = "4.2"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Stage A0.5 — Examination Preflight
# ---------------------------------------------------------------------------


class PreflightField(BaseModel):
    value: Any = None
    source: str = "unknown"
    verified: bool = False
    uncertainty_reason: str = ""


class DocumentCharacteristics(BaseModel):
    has_sections: bool = False
    section_count_estimate: int = 0
    has_mcqs: bool = False
    has_subquestions: bool = False
    has_tables: bool = False
    has_diagrams: bool = False
    diagram_count: int = 0
    has_mathematical_notation: bool = False
    math_expression_count: int = 0
    has_continuation_headers: bool = False
    continuation_header_pages: list[int] = Field(default_factory=list)
    has_ocr_modality_anomalies: bool = False
    ocr_anomaly_count: int = 0
    has_low_confidence_pages: bool = False
    low_confidence_pages: list[int] = Field(default_factory=list)
    has_dense_multi_page_handwriting: bool = False


class ExaminationPreflight(BaseModel):
    schema_version: str = SCHEMA_VERSION_V42
    submission_id: str = ""
    question_document_id: str = ""
    answer_document_id: str = ""
    subject: PreflightField = Field(default_factory=PreflightField)
    board: PreflightField = Field(default_factory=PreflightField)
    class_level: PreflightField = Field(default_factory=PreflightField)
    exam_title: PreflightField = Field(default_factory=PreflightField)
    declared_max_marks: PreflightField = Field(default_factory=PreflightField)
    question_page_count: int = 0
    answer_page_count: int = 0
    detected_sections_preview: list[dict[str, Any]] = Field(default_factory=list)
    characteristics: DocumentCharacteristics = Field(default_factory=DocumentCharacteristics)
    ocr_confidence_warnings: list[str] = Field(default_factory=list)
    recommended_verification_strategy: str = "standard"
    requires_early_visual_recovery: bool = False
    early_recovery_reasons: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Stage A1 — First-Class Sections & Decoupled Evidence Characteristics
# ---------------------------------------------------------------------------

SectionQuestionTypeHint = Literal[
    "mcq",
    "subjective",
    "mixed",
    "numerical",
    "proof",
    "short_answer",
    "long_answer",
    "unknown",
]


class ExaminationSection(BaseModel):
    section_id: str
    original_section_label: str
    normalized_section_label: str
    title: str = ""
    instructions_raw: str = ""
    instructions_verified: str = ""
    question_type_hint: SectionQuestionTypeHint = "unknown"
    marks_per_question: float | None = None
    declared_section_marks: float | None = None
    computed_section_marks: float | None = None
    required_attempt_count: int | None = None
    total_available_questions: int = 0
    choice_groups: list[str] = Field(default_factory=list)
    question_ids: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    source_regions: list[SourceRegionV4] = Field(default_factory=list)
    extraction_status: Literal["complete", "partial", "uncertain"] = "complete"
    uncertainty_reasons: list[str] = Field(default_factory=list)


ResponseTypeV42 = Literal[
    "mcq",
    "numerical",
    "mathematical_proof",
    "short_answer",
    "long_answer",
    "diagram_based",
    "fill_in_blank",
    "match_following",
    "unknown",
]


class EvidenceCharacteristics(BaseModel):
    """Decoupled structural & modality properties independent of question_type."""

    response_type: ResponseTypeV42 = "unknown"
    requires_diagram_interpretation: bool = False
    requires_student_diagram: bool = False
    contains_mathematical_notation: bool = False
    contains_table: bool = False
    requires_calculation: bool = False
    requires_proof: bool = False
    requires_multiple_steps: bool = False
    has_shared_context: bool = False
    has_internal_choice: bool = False
    question_fidelity: Literal["verified", "ocr_unverified", "corrupted_ocr_suspected"] = "ocr_unverified"
    fidelity_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage A2 — Identifier Candidates, Split/Merge Transformations, Math Working & MCQs
# ---------------------------------------------------------------------------


class IdentifierCandidate(BaseModel):
    interpretation_type: Literal[
        "explicit_parent",
        "explicit_compound",
        "roman_subquestion",
        "alpha_subquestion",
        "bare_number_parent",
        "ambiguous_roman_vs_parent",
        "implicit_continuation",
        "visual_recovered",
    ]
    candidate_question_id: str | None = None
    candidate_parent_id: str | None = None
    candidate_sub_label: str | None = None
    plausibility: Literal["high", "medium", "low"] = "medium"
    reason: str = ""


class IdentifierCandidateRecord(BaseModel):
    answer_id: str
    raw_label: str = ""
    normalized_label: str = ""
    active_parent_candidates: list[str] = Field(default_factory=list)
    candidate_interpretations: list[IdentifierCandidate] = Field(default_factory=list)
    candidate_question_ids: list[str] = Field(default_factory=list)
    identifier_status: Literal["unambiguous", "ambiguous", "missing", "visually_verified"] = "unambiguous"
    requires_visual_verification: bool = False
    reasons: list[str] = Field(default_factory=list)


class AnswerTransformationEvent(BaseModel):
    event_id: str
    operation: Literal["split", "merge", "relabel", "continuation_header_strip"]
    source_answer_ids: list[str] = Field(default_factory=list)
    resulting_answer_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    triggered_by: Literal["deterministic_layout", "early_visual_recovery", "mapping_proposal", "validation_recovery"] = "deterministic_layout"
    source_line_ids_before: list[str] = Field(default_factory=list)
    source_line_ids_after: list[str] = Field(default_factory=list)
    source_evidence_preserved: bool = True
    transformation_version: int = 1
    timestamp: str = Field(default_factory=utc_now_iso)


class OCRModalityAnomaly(BaseModel):
    anomaly_id: str
    document_type: Literal["question_paper", "answer_script"]
    block_id: str = ""
    answer_id: str | None = None
    question_id: str | None = None
    anomaly_type: Literal[
        "chemical_smiles_in_non_chemistry",
        "corrupted_math_symbols",
        "garbled_angle_or_operator",
        "embedded_continuation_header",
        "unexpected_markup",
        "other",
    ] = "other"
    raw_excerpt: str = ""
    page_number: int | None = None
    requires_visual_verification: bool = True
    resolution_status: Literal["unresolved", "visually_resolved", "review_required"] = "unresolved"
    resolved_transcription: str = ""


class MathematicalWorkingStep(BaseModel):
    step_index: int
    step_type: Literal[
        "given_quantity",
        "set_enumeration",
        "formula",
        "substitution",
        "calculation",
        "final_answer",
        "rough_work",
        "crossed_out",
        "other",
    ] = "calculation"
    raw_expression: str = ""
    normalized_expression: str = ""
    is_crossed_out: bool = False
    page_number: int | None = None
    note: str = ""


class FinalAnswerCandidate(BaseModel):
    value_raw: str = ""
    value_normalized: str = ""
    source_step_index: int | None = None
    confidence: Literal["high", "medium", "low", "uncertain"] = "medium"
    conflicts_with_ocr: bool = False
    note: str = ""


class MathematicalWorkingRecord(BaseModel):
    answer_id: str
    question_id_candidate: str | None = None
    given_quantities: list[str] = Field(default_factory=list)
    sets_or_enumerations: list[str] = Field(default_factory=list)
    formulas_stated: list[str] = Field(default_factory=list)
    substitutions: list[str] = Field(default_factory=list)
    calculation_steps: list[MathematicalWorkingStep] = Field(default_factory=list)
    final_answer_candidates: list[FinalAnswerCandidate] = Field(default_factory=list)
    crossed_out_working: list[str] = Field(default_factory=list)
    unresolved_anomalies: list[str] = Field(default_factory=list)
    fidelity_notes: list[str] = Field(default_factory=list)


class MCQStudentResponseRecord(BaseModel):
    answer_id: str
    question_id_candidate: str | None = None
    selected_option_label: str | None = None
    normalized_option_id: str | None = None
    written_answer_raw: str = ""
    written_answer_normalized: str = ""
    selection_evidence_type: Literal[
        "written_label_only",
        "written_label_and_value",
        "written_value_only",
        "graphical_selection",
        "crossed_out_only",
        "ambiguous",
        "missing",
    ] = "missing"
    label_value_conflict: bool = False
    conflict_detail: str = ""
    selection_status: Literal[
        "explicit_verified",
        "explicit_unverified",
        "conflict_review_required",
        "ambiguous",
        "missing",
    ] = "missing"
    requires_visual_verification: bool = False
    source_regions: list[SourceRegionV4] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage A3/A4 — Answer Presence Semantics, Budget Report & Readiness Gating
# ---------------------------------------------------------------------------

AnswerPresenceState = Literal[
    "answered_verified",
    "answered_unverified",
    "mapping_unresolved",
    "absence_unverified",
    "verified_unanswered",
    "crossed_out",
    "unreadable",
    "unattempted_optional",
    "conflicting_evidence",
]


class StageBudgetAllocation(BaseModel):
    stage_name: str
    reserved_calls: int = 0
    max_calls: int = 0
    used_calls: int = 0
    skipped_calls: int = 0
    deduplicated_hits: int = 0
    exhausted: bool = False


class VerificationBudgetReport(BaseModel):
    schema_version: str = SCHEMA_VERSION_V42
    total_call_cap: int = 0
    total_calls_used: int = 0
    total_skipped_calls: int = 0
    total_deduplicated_hits: int = 0
    total_images_sent: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_estimated_cost_usd: float = 0.0
    max_input_tokens: int = 0
    max_output_tokens: int = 0
    budget_exhausted: bool = False
    exhaustion_reasons: list[str] = Field(default_factory=list)
    stage_allocations: dict[str, StageBudgetAllocation] = Field(default_factory=dict)
    computation_inputs: dict[str, Any] = Field(default_factory=dict)


class EvaluationReadinessDecision(BaseModel):
    schema_version: str = SCHEMA_VERSION_V42
    evaluation_readiness: Literal[
        "ready",
        "ready_with_review_items",
        "partial_evaluation_only",
        "blocked_structural_failure",
    ] = "ready"
    evaluation_allowed: bool = True
    publish_learning_profile: bool = True
    structural_validation: Literal["passed", "passed_with_warnings", "recovery_required", "failed"] = "passed"
    question_completeness_validation: Literal["passed", "passed_with_warnings", "recovery_required", "failed"] = "passed"
    marks_reconciliation_status: Literal["reconciled", "mismatch", "not_verifiable"] = "not_verifiable"
    mapping_validation: Literal["passed", "passed_with_warnings", "recovery_required", "failed"] = "passed"
    eligible_question_ids: list[str] = Field(default_factory=list)
    blocked_question_ids: list[str] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
