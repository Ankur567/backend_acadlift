"""Versioned V4 data contracts for AcadLift's examination intelligence pipeline.

Defines strongly typed, versioned schemas for:
- Stage A0: OCR normalization, document blocks, and typed visual assets.
- Stage A1: Independent, immutable hierarchical question inventory.
- Stage A2: Independent student answer inventory with evidence preservation.
- Stage A3: Hybrid 4-level question-answer mapping with candidate audit trail.
- Stage A4: Mandatory extraction & mapping verification and bounded recovery.
- Metrics & audit provenance.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "4.0"

DocumentType = Literal["question_paper", "answer_script", "combined"]

BlockType = Literal[
    "document_header",
    "continuation_header",
    "section_heading",
    "question_heading",
    "question_stem",
    "subquestion",
    "mcq_option",
    "marks_cell",
    "mathematical_expression",
    "diagram",
    "answer_heading",
    "answer_paragraph",
    "student_drawing",
    "teacher_annotation",
    "table_row",
    "unknown_region",
]

AssetRole = Literal[
    "question_identifier",
    "question_diagram",
    "mcq_graphical_option",
    "student_answer_diagram",
    "mathematical_working",
    "handwritten_text_region",
    "teacher_annotation",
    "unknown",
]

AssetResolutionStatus = Literal[
    "resolved_crop",
    "recovered_from_page",
    "unresolved",
    "missing",
]

QuestionType = Literal[
    "mcq",
    "numerical",
    "short_answer",
    "long_answer",
    "diagram_based",
    "assertion_reason",
    "fill_in_the_blank",
    "true_or_false",
    "case_based",
    "multipart",
    "other",
    "unknown",
]

MarksAllocationStatus = Literal[
    "explicit",
    "shared_parent",
    "section_inherited",
    "unknown",
    "optional_choice",
]

ExtractionStatus = Literal[
    "complete",
    "partial",
    "visually_verified",
    "needs_visual_verification",
    "uncertain",
]

AnswerStateV4 = Literal[
    "answered",
    "partially_answered",
    "crossed_out",
    "diagram_only",
    "unreadable",
    "uncertain",
    "not_answered",
]

AnswerContentType = Literal[
    "text",
    "mcq_choice",
    "mathematical_working",
    "diagram",
    "mixed",
    "crossed_out_fragment",
    "empty",
    "unknown",
]

ConfidenceIndicator = Literal["high", "medium", "low", "uncertain"]

MappingMethod = Literal[
    "exact_id",
    "contextual",
    "semantic_llm",
    "visual_resolution",
    "unanswered",
    "unresolved",
]

ValidationStatus = Literal[
    "passed",
    "passed_with_warnings",
    "recovery_required",
    "failed",
    "manual_review_required",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Stage A0 — OCR normalization and document structure reconstruction
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    top_left_x: float
    top_left_y: float
    width: float
    height: float
    polygon: list[list[float]] | None = None


class SourceRegionV4(BaseModel):
    document_type: DocumentType
    document_id: str = ""
    page_number: int | None = None
    line_ids: list[str] = Field(default_factory=list)
    block_ids: list[str] = Field(default_factory=list)
    bounding_box: BoundingBox | None = None
    note: str = ""


class TypedImageAsset(BaseModel):
    asset_id: str
    document_type: DocumentType
    document_id: str
    page_number: int | None = None
    asset_role: AssetRole = "unknown"
    source_reference: str
    storage_reference: str = ""
    bounding_box: BoundingBox | None = None
    associated_question_id: str | None = None
    associated_answer_id: str | None = None
    associated_option_id: str | None = None
    resolution_status: AssetResolutionStatus = "unresolved"
    notes: list[str] = Field(default_factory=list)


class DocumentBlock(BaseModel):
    block_id: str
    document_id: str
    document_type: DocumentType
    page_number: int | None = None
    reading_order: int
    block_type: BlockType = "unknown_region"
    raw_text: str = ""
    normalized_text: str = ""
    source_line_ids: list[str] = Field(default_factory=list)
    bounding_box: BoundingBox | None = None
    image_refs: list[str] = Field(default_factory=list)
    math_expressions: list[str] = Field(default_factory=list)
    confidence: float | None = None
    is_handwritten: bool | None = None
    is_printed: bool | None = None
    structural_context: dict[str, Any] = Field(default_factory=dict)
    normalization_warnings: list[str] = Field(default_factory=list)


class PageDimension(BaseModel):
    page_number: int
    width: float | None = None
    height: float | None = None
    page_confidence: float | None = None
    image_id: str | None = None
    render_path: str | None = None


class NormalizedDocument(BaseModel):
    schema_version: str = SCHEMA_VERSION
    document_id: str
    document_type: DocumentType
    source_pack_dir: str = ""
    raw_mmd: str = ""
    page_count: int = 0
    page_dimensions: list[PageDimension] = Field(default_factory=list)
    blocks: list[DocumentBlock] = Field(default_factory=list)
    image_assets: list[TypedImageAsset] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    normalization_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage A1 — Independent question inventory extraction
# ---------------------------------------------------------------------------


class MCQOption(BaseModel):
    option_id: str
    label: str  # canonical lowercase letter: "a", "b", "c", "d", ...
    text_raw: str = ""
    text_verified: str = ""
    image_assets: list[str] = Field(default_factory=list)
    is_complete: bool = True
    visually_verified: bool = False


class QuestionUnit(BaseModel):
    question_id: str
    original_question_label: str
    canonical_question_id: str
    parent_question_id: str | None = None
    section_id: str | None = None
    question_type: QuestionType = "unknown"
    question_text_raw: str = ""
    question_text_verified: str = ""
    shared_context: str = ""
    options: list[MCQOption] = Field(default_factory=list)
    max_marks: float | None = None
    parent_max_marks: float | None = None
    marks_allocation_status: MarksAllocationStatus = "unknown"
    is_optional: bool = False
    choice_group_id: str | None = None
    subquestions: list[str] = Field(default_factory=list)  # child canonical IDs
    is_assessable: bool = True
    question_source_regions: list[SourceRegionV4] = Field(default_factory=list)
    source_line_ids: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    image_assets: list[str] = Field(default_factory=list)
    math_expressions: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    extraction_status: ExtractionStatus = "complete"
    requires_visual_verification: bool = False
    visual_verification_reasons: list[str] = Field(default_factory=list)
    visual_verification_used: bool = False
    uncertainty_reasons: list[str] = Field(default_factory=list)
    # V4.2 backward-compatible structural extensions
    evidence_characteristics: dict[str, Any] | None = None
    selection_mode: Literal["single_choice", "multi_choice", "unknown"] | None = None


class QuestionInventoryV4(BaseModel):
    schema_version: str = SCHEMA_VERSION
    version: int = 1
    document_id: str
    exam_title: str | None = None
    subject_guess: str | None = None
    class_level: int | str | None = None
    declared_max_marks: float | None = None
    computed_max_marks: float | None = None
    sections: list[dict[str, Any]] = Field(default_factory=list)
    parent_questions: list[QuestionUnit] = Field(default_factory=list)
    assessable_units: list[QuestionUnit] = Field(default_factory=list)
    image_assets: list[TypedImageAsset] = Field(default_factory=list)
    immutable_hash: str = ""
    extraction_warnings: list[str] = Field(default_factory=list)
    ocr_uncertainties: list[str] = Field(default_factory=list)

    def compute_immutable_hash(self) -> str:
        """Compute deterministic SHA-256 over immutable question inventory fields."""
        canonical = {
            "version": self.version,
            "declared_max_marks": self.declared_max_marks,
            "parent_questions": [
                {
                    "canonical_question_id": q.canonical_question_id,
                    "original_question_label": q.original_question_label,
                    "parent_question_id": q.parent_question_id,
                    "section_id": q.section_id,
                    "question_text_raw": q.question_text_raw,
                    "question_text_verified": q.question_text_verified,
                    "max_marks": q.max_marks,
                    "marks_allocation_status": q.marks_allocation_status,
                    "subquestions": q.subquestions,
                }
                for q in self.parent_questions
            ],
            "assessable_units": [
                {
                    "canonical_question_id": u.canonical_question_id,
                    "original_question_label": u.original_question_label,
                    "parent_question_id": u.parent_question_id,
                    "section_id": u.section_id,
                    "question_text_raw": u.question_text_raw,
                    "question_text_verified": u.question_text_verified,
                    "shared_context": u.shared_context,
                    "options": [
                        {
                            "label": o.label,
                            "text_raw": o.text_raw,
                            "text_verified": o.text_verified,
                            "image_assets": o.image_assets,
                        }
                        for o in u.options
                    ],
                    "max_marks": u.max_marks,
                    "parent_max_marks": u.parent_max_marks,
                    "marks_allocation_status": u.marks_allocation_status,
                }
                for u in self.assessable_units
            ],
        }
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def seal(self) -> "QuestionInventoryV4":
        """Seal the inventory with an immutable content hash."""
        self.immutable_hash = self.compute_immutable_hash()
        return self


# ---------------------------------------------------------------------------
# Stage A2 — Independent student answer inventory extraction
# ---------------------------------------------------------------------------


class AnswerCorrection(BaseModel):
    original_text: str = ""
    corrected_text: str = ""
    correction_type: Literal["crossed_out", "overwritten", "inserted", "margin_replacement", "other"] = "other"
    page_number: int | None = None
    note: str = ""


class TeacherAnnotation(BaseModel):
    annotation_type: Literal["tick", "cross", "marks_awarded", "comment", "correction", "circle", "other"] = "other"
    text: str = ""
    marks_awarded: float | None = None
    page_number: int | None = None
    evidence_note: str = ""


class AnswerBlock(BaseModel):
    answer_id: str
    detected_question_label: str = ""
    normalized_question_label: str = ""
    detected_parent_label: str | None = None
    detected_section_label: str | None = None
    answer_text_raw: str = ""
    answer_text_normalized: str = ""
    visual_transcription: str = ""
    answer_text_final: str = ""
    content_type: AnswerContentType = "unknown"
    answer_state: AnswerStateV4 = "answered"
    source_regions: list[SourceRegionV4] = Field(default_factory=list)
    source_line_ids: list[str] = Field(default_factory=list)
    answer_page_numbers: list[int] = Field(default_factory=list)
    image_assets: list[str] = Field(default_factory=list)
    math_expressions: list[str] = Field(default_factory=list)
    crossed_out_content: list[str] = Field(default_factory=list)
    corrections: list[AnswerCorrection] = Field(default_factory=list)
    teacher_annotations: list[TeacherAnnotation] = Field(default_factory=list)
    uncertain_observations: list[str] = Field(default_factory=list)
    identifier_confidence: ConfidenceIndicator = "medium"
    identifier_confidence_reason: str = ""
    transcription_confidence: ConfidenceIndicator = "medium"
    transcription_confidence_reason: str = ""
    extraction_status: ExtractionStatus = "complete"
    continuation_of: str | None = None
    requires_visual_verification: bool = False
    visual_verification_reasons: list[str] = Field(default_factory=list)
    visual_verification_used: bool = False
    reading_order: int = 0
    # V4.2 backward-compatible segmentation & modality extensions
    identifier_candidates: dict[str, Any] | None = None
    ocr_anomalies: list[dict[str, Any]] = Field(default_factory=list)
    transformation_history: list[str] = Field(default_factory=list)


class NonAnswerBlock(BaseModel):
    block_id: str
    classification: Literal[
        "document_header",
        "continuation_header",
        "student_metadata",
        "invigilator_signature",
        "teacher_total_marks",
        "margin_noise",
        "blank_page_artifact",
        "other",
    ] = "other"
    text_redacted: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    source_line_ids: list[str] = Field(default_factory=list)
    image_assets: list[str] = Field(default_factory=list)
    reason: str = ""


class AnswerInventoryV4(BaseModel):
    schema_version: str = SCHEMA_VERSION
    version: int = 1
    document_id: str
    student_name_present: bool = False
    teacher_total_marks_reference: dict[str, Any] | None = None
    answers: list[AnswerBlock] = Field(default_factory=list)
    non_answer_blocks: list[NonAnswerBlock] = Field(default_factory=list)
    image_assets: list[TypedImageAsset] = Field(default_factory=list)
    unassociated_image_assets: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    ocr_uncertainties: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage A3 — Hybrid question-answer mapping engine
# ---------------------------------------------------------------------------


class MappingCandidate(BaseModel):
    answer_id: str
    detected_label: str = ""
    normalized_label: str = ""
    candidate_question_ids: list[str] = Field(default_factory=list)
    selected_question_id: str | None = None  # None means unresolved
    mapping_method: MappingMethod = "unresolved"
    supporting_evidence: list[str] = Field(default_factory=list)
    confidence_indicator: ConfidenceIndicator = "medium"
    ambiguity_reason: str = ""
    requires_review: bool = False
    visual_verification_used: bool = False


class MappedQuestionUnit(BaseModel):
    """One independently assessable question unit paired with its student evidence."""

    question_id: str
    canonical_question_id: str
    original_question_label: str
    parent_question_id: str | None = None
    section_id: str | None = None
    question_type: QuestionType = "unknown"
    question_text_raw: str = ""
    question_text_verified: str = ""
    shared_context: str = ""
    options: list[MCQOption] = Field(default_factory=list)
    max_marks: float | None = None
    parent_max_marks: float | None = None
    marks_allocation_status: MarksAllocationStatus = "unknown"
    topics: list[str] = Field(default_factory=list)

    # Answer association
    answer_ids: list[str] = Field(default_factory=list)
    answer_state: AnswerStateV4 = "not_answered"
    answer_presence_state: str = "absence_unverified"
    answer_text_raw: str = ""
    answer_text_normalized: str = ""
    visual_transcription: str = ""
    answer_text_final: str = ""
    crossed_out_content: list[str] = Field(default_factory=list)
    corrections: list[AnswerCorrection] = Field(default_factory=list)
    # Kept strictly separate from independent AI grading inputs
    teacher_annotations: list[TeacherAnnotation] = Field(default_factory=list)
    math_expressions: list[str] = Field(default_factory=list)

    # Independent provenance for question paper vs answer script
    question_page_numbers: list[int] = Field(default_factory=list)
    answer_page_numbers: list[int] = Field(default_factory=list)
    question_line_ids: list[str] = Field(default_factory=list)
    answer_line_ids: list[str] = Field(default_factory=list)
    question_source_regions: list[SourceRegionV4] = Field(default_factory=list)
    answer_source_regions: list[SourceRegionV4] = Field(default_factory=list)
    question_image_assets: list[str] = Field(default_factory=list)
    answer_image_assets: list[str] = Field(default_factory=list)

    # Mapping metadata & uncertainty
    mapping_method: MappingMethod = "unanswered"
    mapping_evidence: list[str] = Field(default_factory=list)
    confidence_indicator: ConfidenceIndicator = "high"
    visual_verification_used: bool = False
    requires_review: bool = False
    uncertainty_reasons: list[str] = Field(default_factory=list)


class MappingResultV4(BaseModel):
    schema_version: str = SCHEMA_VERSION
    mapping_version: int = 1
    question_inventory_version: int = 1
    question_inventory_hash: str = ""
    answer_inventory_version: int = 1
    input_mode: Literal["separate", "combined"] = "separate"
    layout: dict[str, Any] = Field(default_factory=dict)
    mapped_units: list[MappedQuestionUnit] = Field(default_factory=list)
    candidates: list[MappingCandidate] = Field(default_factory=list)
    unmapped_answers: list[str] = Field(default_factory=list)
    merged_continuations: dict[str, str] = Field(default_factory=dict)
    discarded_non_answer_blocks: list[str] = Field(default_factory=list)
    strategy_summary: dict[str, int] = Field(default_factory=dict)
    mapping_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage A4 — Mandatory verification & targeted recovery
# ---------------------------------------------------------------------------


class ValidationIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    rule: str
    message: str
    affected_question_ids: list[str] = Field(default_factory=list)
    affected_answer_ids: list[str] = Field(default_factory=list)
    recommended_recovery: str | None = None


class RecoveryAction(BaseModel):
    action_id: str
    action_type: str
    target_question_id: str | None = None
    target_answer_id: str | None = None
    target_pages: list[int] = Field(default_factory=list)
    reason: str
    attempt: int = 1
    status: Literal["applied", "no_change", "failed", "skipped_budget", "escalated"] = "applied"
    outcome_summary: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class MarksReconciliation(BaseModel):
    declared_max_marks: float | None = None
    computed_parent_marks: float | None = None
    parent_marks_breakdown: dict[str, float | None] = Field(default_factory=dict)
    reconciled: bool = False
    reconciliation_status: Literal["reconciled", "mismatch", "not_verifiable"] = "not_verifiable"
    discrepancy: float | None = None
    derivation: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class MappingValidationReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    validation_status: ValidationStatus = "failed"
    evaluation_allowed: bool = False
    question_inventory_version: int = 1
    answer_inventory_version: int = 1
    mapping_version: int = 1
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    affected_question_ids: list[str] = Field(default_factory=list)
    affected_answer_ids: list[str] = Field(default_factory=list)
    recovery_actions: list[RecoveryAction] = Field(default_factory=list)
    unresolved_items: list[dict[str, Any]] = Field(default_factory=list)
    coverage_metrics: dict[str, Any] = Field(default_factory=dict)
    marks_reconciliation: MarksReconciliation = Field(default_factory=MarksReconciliation)
    validation_timestamp: str = Field(default_factory=utc_now_iso)
