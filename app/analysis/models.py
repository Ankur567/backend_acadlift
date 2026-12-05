"""Pydantic schemas and consistency validation for multi-stage script analysis."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

AnswerState = Literal[
    "not_answered",
    "unreadable",
    "partially_answered",
    "answered",
    "crossed_out",
    "diagram_only",
    "uncertain",
]
QuestionStatus = Literal["strong", "partial", "weak", "uncertain"]
LayoutMode = Literal["same_page_mixed", "answers_separate", "unclear"]
ErrorCategory = Literal[
    "conceptual",
    "unit_conversion",
    "arithmetic",
    "formula_application",
    "reasoning",
    "diagram",
    "incomplete_answer",
    "ocr_uncertainty",
]
Severity = Literal["low", "medium", "high"]


class AssessmentError(BaseModel):
    category: ErrorCategory
    description: str
    evidence: str = ""
    source_ref: str = ""
    expected: str = ""
    severity: Severity = "medium"
    intervention: str = ""

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: Any) -> str:
        if value is None:
            return "reasoning"
        text = str(value).strip().lower().replace(" ", "_").replace("-", "_")
        aliases = {
            "concept": "conceptual",
            "concept_error": "conceptual",
            "unit": "unit_conversion",
            "units": "unit_conversion",
            "math": "arithmetic",
            "calculation": "arithmetic",
            "formula": "formula_application",
            "incomplete": "incomplete_answer",
            "ocr": "ocr_uncertainty",
        }
        text = aliases.get(text, text)
        allowed = {
            "conceptual",
            "unit_conversion",
            "arithmetic",
            "formula_application",
            "reasoning",
            "diagram",
            "incomplete_answer",
            "ocr_uncertainty",
        }
        return text if text in allowed else "reasoning"


class SourceRegion(BaseModel):
    page: int | None = None
    line_id: str | None = None
    region: dict[str, Any] | None = None
    note: str = ""


class ExtractedSubquestion(BaseModel):
    number: str = ""
    question_text: str = ""
    answer_text_raw: str = ""
    answer_state: AnswerState = "answered"
    image_refs: list[str] = Field(default_factory=list)
    math_expressions: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    crossed_out: list[str] = Field(default_factory=list)
    uncertain_spans: list[str] = Field(default_factory=list)


class ExtractedQuestion(BaseModel):
    number: str
    question_text: str = ""
    answer_text_raw: str = ""
    answer_interpretation: str = ""
    answer_state: AnswerState = "answered"
    page_numbers: list[int] = Field(default_factory=list)
    image_refs: list[str] = Field(default_factory=list)
    missing_image_refs: list[str] = Field(default_factory=list)
    math_expressions: list[str] = Field(default_factory=list)
    source_regions: list[SourceRegion] = Field(default_factory=list)
    source_line_ids: list[str] = Field(default_factory=list)
    crossed_out_or_corrected: list[str] = Field(default_factory=list)
    teacher_annotations: list[str] = Field(default_factory=list)
    uncertain_observations: list[str] = Field(default_factory=list)
    subquestions: list[ExtractedSubquestion] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)

    @field_validator("answer_state", mode="before")
    @classmethod
    def _normalize_state(cls, value: Any) -> str:
        if value is None:
            return "answered"
        text = str(value).strip().lower().replace(" ", "_")
        aliases = {
            "partial": "partially_answered",
            "partial_answer": "partially_answered",
            "missing": "not_answered",
            "blank": "not_answered",
            "none": "not_answered",
            "unclear": "unreadable",
            "struck_through": "crossed_out",
            "strikethrough": "crossed_out",
        }
        text = aliases.get(text, text)
        allowed = {
            "not_answered",
            "unreadable",
            "partially_answered",
            "answered",
            "crossed_out",
            "diagram_only",
            "uncertain",
        }
        return text if text in allowed else "answered"


def _coerce_note_list(value: Any) -> list[str]:
    """LLM often returns note objects; normalize to plain strings."""
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    out: list[str] = []
    for item in value:
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, str):
            text = item.strip()
            if text:
                out.append(text)
            continue
        if isinstance(item, dict):
            parts: list[str] = []
            page = item.get("page_number") or item.get("page")
            if page is not None:
                parts.append(f"p{page}")
            for key in (
                "description",
                "note",
                "text",
                "message",
                "uncertainty",
                "reason",
                "detail",
            ):
                raw = item.get(key)
                if raw:
                    parts.append(str(raw).strip())
                    break
            else:
                # Fall back to a compact JSON-ish summary without dumping huge blobs.
                compact = ", ".join(
                    f"{k}={v}" for k, v in list(item.items())[:4] if v not in (None, "")
                )
                if compact:
                    parts.append(compact)
            text = ": ".join(parts).strip()
            if text:
                out.append(text)
            continue
        text = str(item).strip()
        if text:
            out.append(text)
    return out


class ExtractionResult(BaseModel):
    student_name: str | None = None
    subject_guess: str | None = None
    class_level: int | str | None = None
    layout: dict[str, Any] = Field(default_factory=dict)
    questions: list[ExtractedQuestion] = Field(default_factory=list)
    unassociated_image_refs: list[str] = Field(default_factory=list)
    ocr_uncertainties: list[str] = Field(default_factory=list)

    @field_validator("ocr_uncertainties", "unassociated_image_refs", mode="before")
    @classmethod
    def _coerce_notes(cls, value: Any) -> list[str]:
        return _coerce_note_list(value)


class QuestionInventoryItem(BaseModel):
    number: str
    question_text: str = ""
    max_marks: float | None = None
    inferred: bool = False
    page_numbers: list[int] = Field(default_factory=list)
    source_line_ids: list[str] = Field(default_factory=list)
    image_refs: list[str] = Field(default_factory=list)
    subquestions: list[ExtractedSubquestion] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)


class QuestionInventory(BaseModel):
    student_name: str | None = None
    subject_guess: str | None = None
    class_level: int | str | None = None
    questions: list[QuestionInventoryItem] = Field(default_factory=list)
    ocr_uncertainties: list[str] = Field(default_factory=list)

    @field_validator("ocr_uncertainties", mode="before")
    @classmethod
    def _coerce_ocr_uncertainties(cls, value: Any) -> list[str]:
        return _coerce_note_list(value)


class AnswerInventoryItem(BaseModel):
    number_guess: str = ""
    answer_text_raw: str = ""
    answer_interpretation: str = ""
    answer_state: AnswerState = "answered"
    page_numbers: list[int] = Field(default_factory=list)
    image_refs: list[str] = Field(default_factory=list)
    missing_image_refs: list[str] = Field(default_factory=list)
    math_expressions: list[str] = Field(default_factory=list)
    source_line_ids: list[str] = Field(default_factory=list)
    crossed_out_or_corrected: list[str] = Field(default_factory=list)
    teacher_annotations: list[str] = Field(default_factory=list)
    uncertain_observations: list[str] = Field(default_factory=list)
    subanswers: list[ExtractedSubquestion] = Field(default_factory=list)

    @field_validator("answer_state", mode="before")
    @classmethod
    def _normalize_answer_state(cls, value: Any) -> str:
        return ExtractedQuestion._normalize_state(value)

    @field_validator(
        "uncertain_observations",
        "crossed_out_or_corrected",
        "teacher_annotations",
        mode="before",
    )
    @classmethod
    def _coerce_observation_lists(cls, value: Any) -> list[str]:
        return _coerce_note_list(value)


class AnswerInventory(BaseModel):
    answers: list[AnswerInventoryItem] = Field(default_factory=list)
    unassociated_image_refs: list[str] = Field(default_factory=list)
    ocr_uncertainties: list[str] = Field(default_factory=list)

    @field_validator("ocr_uncertainties", "unassociated_image_refs", mode="before")
    @classmethod
    def _coerce_notes(cls, value: Any) -> list[str]:
        return _coerce_note_list(value)


class DiagramAssessment(BaseModel):
    """V3: separate physical presence from scientific correctness."""

    presence: Literal["present", "absent", "uncertain"] = "uncertain"
    correctness: Literal[
        "correct", "partially_correct", "incorrect", "not_assessable"
    ] = "not_assessable"
    # Legacy bool kept for compatibility with older reports.
    present: bool | None = None
    complete: bool | None = None
    notes: str = ""
    checked_components: list[str] = Field(default_factory=list)
    missing_components: list[str] = Field(default_factory=list)
    direction_errors: list[str] = Field(default_factory=list)
    image_refs_used: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)

    @field_validator("presence", mode="before")
    @classmethod
    def _norm_presence(cls, value: Any) -> str:
        if value is None:
            return "uncertain"
        text = str(value).strip().lower()
        if text in {"true", "1", "yes"}:
            return "present"
        if text in {"false", "0", "no"}:
            return "absent"
        if text not in {"present", "absent", "uncertain"}:
            return "uncertain"
        return text

    def model_post_init(self, __context: Any) -> None:
        if self.presence == "uncertain":
            # Keep uncertain; bool present is only a compatibility hint.
            if self.present is None:
                self.present = False
            return
        if self.present is None:
            self.present = self.presence == "present"
        elif self.presence not in {"present", "absent"}:
            self.presence = "present" if self.present else "absent"


class RequirementAssessment(BaseModel):
    requirement: str = ""
    student_evidence: str = ""
    assessment: Literal[
        "met", "partially_met", "not_met", "uncertain", "not_attempted"
    ] = "uncertain"
    expected_principle: str = ""
    error_category: ErrorCategory | None = None
    source_page: int | None = None
    source_image: str | None = None
    uncertainty: str = ""
    needs_teacher_review: bool = False

    @field_validator(
        "requirement",
        "student_evidence",
        "expected_principle",
        "uncertainty",
        mode="before",
    )
    @classmethod
    def _coerce_text_fields(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value)

    @field_validator("error_category", mode="before")
    @classmethod
    def _coerce_error_category(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        if text in {"", "none", "null", "n/a", "na", "not_applicable"}:
            return None
        return AssessmentError._normalize_category(value)

    @field_validator("source_page", mode="before")
    @classmethod
    def _coerce_source_page(cls, value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        text = str(value).strip().lower().lstrip("p").strip()
        if not text or text in {"none", "null", "n/a", "na"}:
            return None
        try:
            return int(text)
        except ValueError:
            return None

    @field_validator("needs_teacher_review", mode="before")
    @classmethod
    def _coerce_review_flag(cls, value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)


class EvidenceSpan(BaseModel):
    page_number: int | None = None
    text: str = ""
    ocr_line_ids: list[str] = Field(default_factory=list)
    bounding_box: list[float] | None = None


class EvaluatedQuestion(BaseModel):
    number: str
    question_text: str = ""
    answer_text: str = ""
    answer_text_raw: str = ""
    # V3 OCR separation
    mathpix_raw_text: str = ""
    verified_transcription: str = ""
    interpreted_meaning: str = ""
    answer_interpretation: str = ""
    answer_state: AnswerState = "answered"
    page_numbers: list[int] = Field(default_factory=list)
    image_refs: list[str] = Field(default_factory=list)
    page_image_refs: list[str] = Field(default_factory=list)
    missing_image_refs: list[str] = Field(default_factory=list)
    omitted_image_refs: list[str] = Field(default_factory=list)
    source_regions: list[SourceRegion] = Field(default_factory=list)
    status: QuestionStatus = "uncertain"
    assessment_confidence: float | None = None
    concepts_demonstrated: list[str] = Field(default_factory=list)
    concept_ok: list[str] = Field(default_factory=list)
    concept_errors: list[AssessmentError | dict[str, Any] | str] = Field(
        default_factory=list
    )
    calculation_errors: list[AssessmentError | dict[str, Any] | str] = Field(
        default_factory=list
    )
    diagram_assessment: DiagramAssessment | dict[str, Any] | None = None
    requirements: list[RequirementAssessment | dict[str, Any]] = Field(default_factory=list)
    missing_components: list[str] = Field(default_factory=list)
    uncertain_observations: list[str] = Field(default_factory=list)
    feedback: str = ""
    needs_teacher_review: bool = False
    topics: list[str] = Field(default_factory=list)
    reference_solution_type: Literal["teacher_key", "provisional", "none"] = "none"
    deterministic_checks: list[dict[str, Any]] = Field(default_factory=list)
    visual_verification: dict[str, Any] = Field(default_factory=dict)
    max_marks: float | None = None
    awarded_marks: float | None = None
    evaluation_status: str | None = None
    missing_concepts: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    validation_status: Literal[
        "pending", "passed", "rechecked", "provisional", "needs_review"
    ] = "pending"
    validation_notes: list[str] = Field(default_factory=list)
    review_reason: str = ""
    marks_authoritative: bool = False
    # V4 hierarchical & provenance fields (optional for backward compatibility)
    canonical_question_id: str | None = None
    original_question_label: str | None = None
    parent_question_id: str | None = None
    shared_context: str = ""
    options: list[dict[str, Any]] = Field(default_factory=list)
    parent_max_marks: float | None = None
    marks_allocation_status: str | None = None
    question_image_refs: list[str] = Field(default_factory=list)
    answer_image_refs: list[str] = Field(default_factory=list)
    crossed_out_content: list[str] = Field(default_factory=list)
    mapping_method: str | None = None
    visual_verification_used: bool = False

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, value: Any) -> str:
        if value is None:
            return "uncertain"
        text = str(value).strip().lower()
        if text not in {"strong", "partial", "weak", "uncertain"}:
            return "uncertain"
        return text

    @field_validator("concept_ok", "concepts_demonstrated", mode="before")
    @classmethod
    def _coerce_string_list(cls, value: Any) -> list[str]:
        if value is None or isinstance(value, bool):
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, list):
            out: list[str] = []
            for item in value:
                if item is None or isinstance(item, bool):
                    continue
                text = str(item).strip()
                if text:
                    out.append(text)
            return out
        return [str(value)]

    @field_validator("calculation_errors", "concept_errors", mode="before")
    @classmethod
    def _coerce_error_list(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            value = [value]
        out: list[Any] = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, AssessmentError):
                out.append(item)
            elif isinstance(item, dict):
                out.append(item)
            else:
                out.append(
                    {
                        "category": "arithmetic"
                        if "calc" in str(item).lower() or "arith" in str(item).lower()
                        else "reasoning",
                        "description": str(item),
                        "severity": "medium",
                    }
                )
        return out

    @field_validator("requirements", mode="before")
    @classmethod
    def _coerce_requirements(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            return []
        out: list[Any] = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, RequirementAssessment):
                out.append(item)
                continue
            if isinstance(item, str):
                out.append({"requirement": item, "assessment": "uncertain"})
                continue
            if isinstance(item, dict):
                data = dict(item)
                if not data.get("requirement"):
                    data["requirement"] = (
                        data.get("description")
                        or data.get("text")
                        or data.get("name")
                        or "Requirement"
                    )
                if data.get("student_evidence") is None and data.get("evidence"):
                    data["student_evidence"] = data.get("evidence")
                if data.get("expected_principle") is None and data.get("expected"):
                    data["expected_principle"] = data.get("expected")
                assessment = str(data.get("assessment") or data.get("status") or "uncertain")
                assessment = assessment.strip().lower().replace(" ", "_")
                aliases = {
                    "partial": "partially_met",
                    "partially": "partially_met",
                    "fail": "not_met",
                    "failed": "not_met",
                    "missing": "not_met",
                    "pass": "met",
                    "passed": "met",
                    "ok": "met",
                    "yes": "met",
                    "no": "not_met",
                }
                data["assessment"] = aliases.get(assessment, assessment)
                if data["assessment"] not in {
                    "met",
                    "partially_met",
                    "not_met",
                    "uncertain",
                    "not_attempted",
                }:
                    data["assessment"] = "uncertain"
                out.append(data)
        return out

    def normalized_errors(self) -> list[AssessmentError]:
        out: list[AssessmentError] = []
        for item in list(self.concept_errors) + list(self.calculation_errors):
            if isinstance(item, AssessmentError):
                out.append(item)
            elif isinstance(item, dict):
                payload = {
                    "category": item.get("category") or "conceptual",
                    "description": item.get("description")
                    or item.get("error")
                    or item.get("message")
                    or "",
                    "evidence": item.get("evidence") or "",
                    "source_ref": item.get("source_ref") or item.get("source") or "",
                    "expected": item.get("expected") or "",
                    "severity": item.get("severity") or "medium",
                    "intervention": item.get("intervention") or "",
                }
                try:
                    out.append(AssessmentError.model_validate(payload))
                except ValidationError:
                    out.append(
                        AssessmentError(
                            category="reasoning",
                            description=str(item),
                            severity="medium",
                        )
                    )
            else:
                out.append(
                    AssessmentError(
                        category="reasoning",
                        description=str(item),
                        severity="medium",
                    )
                )
        return out

class TopicAggregate(BaseModel):
    topic: str
    why: str = ""
    question_numbers: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)

    @field_validator("why", mode="before")
    @classmethod
    def _coerce_why(cls, value: Any) -> str:
        """Nova sometimes returns why as {description: ...} instead of a string."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            for key in ("why", "description", "reason", "text", "summary"):
                item = value.get(key)
                if isinstance(item, str) and item.strip():
                    return item
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    @field_validator("evidence", mode="before")
    @classmethod
    def _coerce_evidence(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            out: list[str] = []
            for item in value:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, dict):
                    text = (
                        item.get("text")
                        or item.get("evidence")
                        or item.get("description")
                        or ""
                    )
                    out.append(str(text))
                else:
                    out.append(str(item))
            return out
        return [str(value)]

    @field_validator("question_numbers", mode="before")
    @classmethod
    def _coerce_question_numbers(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (str, int, float)):
            return [str(value)]
        if isinstance(value, list):
            return [str(item) for item in value]
        return [str(value)]


class LearningProfile(BaseModel):
    strength_topics: list[TopicAggregate] = Field(default_factory=list)
    weakness_topics: list[TopicAggregate] = Field(default_factory=list)
    misconceptions: list[dict[str, Any]] = Field(default_factory=list)
    calculation_vs_concept: dict[str, Any] = Field(default_factory=dict)
    # V3 richer profile buckets
    demonstrated_understanding: list[dict[str, Any]] = Field(default_factory=list)
    conceptual_gaps: list[dict[str, Any]] = Field(default_factory=list)
    calculation_difficulties: list[dict[str, Any]] = Field(default_factory=list)
    diagram_skills: list[dict[str, Any]] = Field(default_factory=list)
    uncertain_observations: list[dict[str, Any]] = Field(default_factory=list)
    recommended_interventions: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    summary: str = ""
    caveats: list[str] = Field(default_factory=list)


def _has_unresolved_high_severity(question: EvaluatedQuestion) -> bool:
    return any(
        err.severity == "high"
        and err.category
        in {
            "conceptual",
            "unit_conversion",
            "arithmetic",
            "formula_application",
            "reasoning",
            "diagram",
        }
        for err in question.normalized_errors()
    )


_PLACEHOLDER_REFS = {
    "",
    "image or page",
    "image",
    "page",
    "n/a",
    "none",
    "unknown",
}


def _scrub_placeholder_source_refs(errors: list[Any]) -> list[Any]:
    cleaned = []
    for item in errors:
        if isinstance(item, AssessmentError):
            data = item.model_dump()
            if str(data.get("source_ref") or "").strip().lower() in _PLACEHOLDER_REFS:
                data["source_ref"] = ""
            cleaned.append(AssessmentError.model_validate(data))
        elif isinstance(item, dict):
            data = dict(item)
            if str(data.get("source_ref") or "").strip().lower() in _PLACEHOLDER_REFS:
                data["source_ref"] = ""
            cleaned.append(data)
        else:
            cleaned.append(item)
    return cleaned


def coerce_status_against_errors(question: EvaluatedQuestion) -> EvaluatedQuestion:
    """Downgrade strong when unresolved high-severity errors remain; fix diagram contradictions."""
    data = question.model_dump()
    data["concept_errors"] = _scrub_placeholder_source_refs(
        list(question.concept_errors or [])
    )
    data["calculation_errors"] = _scrub_placeholder_source_refs(
        list(question.calculation_errors or [])
    )
    if not data.get("mathpix_raw_text"):
        data["mathpix_raw_text"] = question.answer_text_raw or question.answer_text
    if not data.get("interpreted_meaning"):
        data["interpreted_meaning"] = question.answer_interpretation

    diagram = data.get("diagram_assessment")
    if isinstance(diagram, dict):
        presence = diagram.get("presence")
        if presence is None and diagram.get("present") is not None:
            presence = "present" if diagram.get("present") else "absent"
            diagram["presence"] = presence
        # Cannot be absent and also report direction/component findings from a drawing.
        has_visual_findings = bool(
            diagram.get("direction_errors")
            or diagram.get("checked_components")
            or diagram.get("missing_components")
        )
        if presence == "absent" and has_visual_findings:
            diagram["presence"] = "uncertain"
            diagram["present"] = None
            diagram["notes"] = (
                (diagram.get("notes") or "")
                + " Presence marked uncertain because visual findings were reported."
            ).strip()
            data["needs_teacher_review"] = True
        data["diagram_assessment"] = diagram

    # OCR-uncertainty errors must not remain categorized as conceptual misconceptions.
    scrubbed_concepts = []
    for err in data.get("concept_errors") or []:
        category = None
        if isinstance(err, dict):
            category = err.get("category")
            desc = err.get("description") or err.get("error") or "OCR uncertainty"
        elif isinstance(err, AssessmentError):
            category = err.category
            desc = err.description
        else:
            scrubbed_concepts.append(err)
            continue
        if category == "ocr_uncertainty":
            notes = list(data.get("uncertain_observations") or [])
            notes.append(desc)
            data["uncertain_observations"] = notes
            data["needs_teacher_review"] = True
            continue
        scrubbed_concepts.append(err)
    data["concept_errors"] = scrubbed_concepts

    q = EvaluatedQuestion.model_validate(data)
    data = q.model_dump()
    # Re-apply OCR scrub after re-validation (AssessmentError objects).
    final_concepts = []
    for err in data.get("concept_errors") or []:
        category = err.get("category") if isinstance(err, dict) else None
        if category == "ocr_uncertainty":
            notes = list(data.get("uncertain_observations") or [])
            notes.append(err.get("description") or err.get("error") or "OCR uncertainty")
            data["uncertain_observations"] = notes
            data["needs_teacher_review"] = True
            continue
        final_concepts.append(err)
    data["concept_errors"] = final_concepts
    q = EvaluatedQuestion.model_validate(data)
    data = q.model_dump()
    if q.status == "strong" and _has_unresolved_high_severity(q):
        data["status"] = "partial"
        data["needs_teacher_review"] = True
        notes = list(q.uncertain_observations)
        notes.append(
            "Status downgraded from strong due to unresolved high-severity error(s)."
        )
        data["uncertain_observations"] = notes
    if q.answer_state in {"not_answered", "unreadable", "crossed_out", "uncertain"} and q.status == "strong":
        data["status"] = "uncertain"
        data["needs_teacher_review"] = True
    if q.answer_state in {"unreadable", "uncertain"} and data.get("awarded_marks") == 0:
        # Unreadable / unresolved answers must not automatically receive zero marks as if incorrect.
        data["awarded_marks"] = None
        data["needs_teacher_review"] = True
    return EvaluatedQuestion.model_validate(data)


def suggest_topics_from_question(question_text: str, topics: list[str]) -> list[str]:
    """Heuristic topic remap so metre-rule problems are not labelled Pulleys."""
    text = (question_text or "").casefold()
    if any(k in text for k in ("metre rule", "meter rule", "metre nule", "meter nule", "non uniform", "non-uniform")):
        return ["Equilibrium", "Principle of moments"]
    if "centre of gravity" in text or "center of gravity" in text or "c.g" in text or "c-g" in text:
        return ["Centre of gravity"]
    if "centripetal" in text or "centrifugal" in text or "circular motion" in text:
        return ["Circular motion"]
    if "moment" in text or "mof" in text:
        return ["Moment of force", "Principle of moments"]
    return topics or []


def validate_extraction(payload: dict[str, Any]) -> tuple[ExtractionResult, list[str]]:
    warnings: list[str] = []
    try:
        result = ExtractionResult.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Extraction schema invalid: {exc}") from exc
    if not result.questions:
        # Hard failure so Stage A retries / repairs instead of producing an empty profile.
        raise ValueError(
            "Extraction returned no questions. "
            "The paper has numbered items; questions[] must be non-empty."
        )
    for question in result.questions:
        if not str(question.number).strip():
            warnings.append("Extraction contains a question with empty number.")
        if (
            question.answer_state == "answered"
            and not (question.answer_text_raw or "").strip()
            and not question.image_refs
        ):
            warnings.append(
                f"Q{question.number}: marked answered but has no text or images."
            )
    return result, warnings


def validate_question_inventory(
    payload: dict[str, Any],
) -> tuple[QuestionInventory, list[str]]:
    warnings: list[str] = []
    try:
        result = QuestionInventory.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Question inventory schema invalid: {exc}") from exc
    if not result.questions:
        raise ValueError(
            "Question extraction returned no questions. "
            "questions[] must be non-empty whenever the paper has numbered items."
        )
    for question in result.questions:
        if not str(question.number).strip():
            warnings.append("Question inventory contains an empty number.")
        if not (question.question_text or "").strip():
            warnings.append(f"Q{question.number}: missing question_text.")
    return result, warnings


def validate_answer_inventory(
    payload: dict[str, Any],
) -> tuple[AnswerInventory, list[str]]:
    warnings: list[str] = []
    try:
        result = AnswerInventory.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Answer inventory schema invalid: {exc}") from exc
    if not result.answers:
        warnings.append("Answer extraction returned an empty answers[] list.")
    for answer in result.answers:
        if (
            answer.answer_state == "answered"
            and not (answer.answer_text_raw or "").strip()
            and not answer.image_refs
        ):
            warnings.append(
                f"Answer guess '{answer.number_guess or '?'}': marked answered but empty."
            )
    return result, warnings


def normalize_question_number(value: str | None) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("question", "").replace("q.", "").replace("q", "")
    text = text.strip(" .:)-")
    return text


def questions_inventory_to_markdown(inventory: QuestionInventory) -> str:
    lines = ["# Question inventory", ""]
    if inventory.subject_guess:
        lines.append(f"Subject guess: {inventory.subject_guess}")
    if inventory.class_level is not None:
        lines.append(f"Class level: {inventory.class_level}")
    if inventory.student_name:
        lines.append(f"Student name: {inventory.student_name}")
    if inventory.subject_guess or inventory.class_level is not None or inventory.student_name:
        lines.append("")
    for question in inventory.questions:
        lines.append(f"## Q{question.number}")
        lines.append("")
        lines.append(question.question_text.strip() or "(no question text)")
        lines.append("")
        if question.subquestions:
            for sub in question.subquestions:
                label = sub.number or "?"
                lines.append(f"- ({label}) {(sub.question_text or '').strip()}")
            lines.append("")
        if question.topics:
            lines.append(f"Topics: {', '.join(question.topics)}")
            lines.append("")
        if question.page_numbers:
            pages = ", ".join(str(page) for page in question.page_numbers)
            lines.append(f"Pages: {pages}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def validate_evaluation(payload: dict[str, Any]) -> tuple[EvaluatedQuestion, list[str]]:
    warnings: list[str] = []
    try:
        question = EvaluatedQuestion.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Evaluation schema invalid: {exc}") from exc
    if question.status not in {"strong", "partial", "weak", "uncertain"}:
        warnings.append(f"Q{question.number}: invalid status {question.status}")
    if question.status == "strong" and _has_unresolved_high_severity(question):
        warnings.append(
            f"Q{question.number}: strong status with high-severity error; will downgrade."
        )
    question = coerce_status_against_errors(question)
    return question, warnings


def validate_profile(
    payload: dict[str, Any], questions: list[EvaluatedQuestion]
) -> tuple[LearningProfile, list[str]]:
    warnings: list[str] = []
    try:
        profile = LearningProfile.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Profile schema invalid: {exc}") from exc

    by_number = {str(q.number): q for q in questions}
    strong_topics = {
        str(q.number)
        for q in questions
        if q.status == "strong" and q.answer_state == "answered"
    }
    for strength in profile.strength_topics:
        if not strength.why.strip():
            warnings.append(f"Strength '{strength.topic}' lacks supporting why/evidence.")
        for qn in strength.question_numbers:
            q = by_number.get(str(qn))
            if q is None:
                warnings.append(
                    f"Strength '{strength.topic}' references missing question {qn}."
                )
                continue
            if q.status in {"weak", "uncertain"} and str(qn) not in strong_topics:
                warnings.append(
                    f"Strength '{strength.topic}' cites Q{qn} with status {q.status}."
                )
            if q.status == "partial" and not q.concepts_demonstrated and not q.concept_ok:
                warnings.append(
                    f"Strength '{strength.topic}' cites partial Q{qn} without demonstrated concepts."
                )

    # Principle 11 / Section 14: Never generate a confirmed conceptual weakness solely from
    # unanswered, crossed-out, unreadable, or extraction-uncertain questions.
    non_evidence_states = {"not_answered", "crossed_out", "unreadable", "uncertain"}
    filtered_weaknesses: list[TopicAggregate] = []
    for weakness in profile.weakness_topics:
        qns = [str(qn) for qn in weakness.question_numbers]
        if qns and all(
            (by_number.get(qn) is not None and by_number[qn].answer_state in non_evidence_states)
            for qn in qns
        ):
            warnings.append(
                f"Weakness '{weakness.topic}' only cited non-attempted/unverified question(s) {qns}; moved to uncertain_observations."
            )
            profile.uncertain_observations.append(
                {
                    "topic": weakness.topic,
                    "description": weakness.why or "No verified student response evidence available.",
                    "question_numbers": qns,
                }
            )
            continue
        filtered_weaknesses.append(weakness)
    profile.weakness_topics = filtered_weaknesses

    graded = [
        q
        for q in questions
        if q.status in {"strong", "partial", "weak"}
        and q.answer_state not in non_evidence_states
    ]
    if len(graded) <= 1 and (profile.strength_topics or profile.weakness_topics):
        warnings.append(
            "Few graded questions; chapter/topic-wide conclusions may be overstated."
        )
        if "Too few graded questions for reliable chapter-level conclusions." not in profile.caveats:
            profile.caveats.append(
                "Too few graded questions for reliable chapter-level conclusions."
            )
    return profile, warnings


def evaluated_to_compat_question(question: EvaluatedQuestion) -> dict[str, Any]:
    """Teacher-facing question object preserving legacy fields plus extensions."""
    topics = suggest_topics_from_question(question.question_text, list(question.topics or []))
    concept_errors = []
    for err in question.normalized_errors():
        if err.category == "ocr_uncertainty":
            continue
        concept_errors.append(
            {
                "error": err.description,
                "evidence": err.evidence,
                "category": err.category,
                "expected": err.expected,
                "severity": err.severity,
                "source_ref": err.source_ref,
                "intervention": err.intervention,
            }
        )
    diagram = question.diagram_assessment
    if isinstance(diagram, DiagramAssessment):
        diagram = diagram.model_dump()
    elif isinstance(diagram, dict):
        diagram = dict(diagram)
    if isinstance(diagram, dict) and diagram.get("presence") and diagram.get("present") is None:
        diagram["present"] = diagram["presence"] == "present"
    return {
        "number": question.number,
        "question_text": question.question_text,
        "answer_text": question.answer_text_raw or question.answer_text,
        "answer_text_raw": question.answer_text_raw or question.answer_text,
        "mathpix_raw_text": question.mathpix_raw_text or question.answer_text_raw,
        "verified_transcription": question.verified_transcription,
        "interpreted_meaning": question.interpreted_meaning
        or question.answer_interpretation,
        "answer_interpretation": question.answer_interpretation,
        "answer_state": question.answer_state,
        "page_numbers": question.page_numbers,
        "source_regions": [
            r.model_dump() if isinstance(r, BaseModel) else r
            for r in question.source_regions
        ],
        "image_refs": question.image_refs,
        "page_image_refs": question.page_image_refs,
        "missing_image_refs": question.missing_image_refs,
        "omitted_image_refs": question.omitted_image_refs,
        "status": question.status,
        "assessment_confidence": question.assessment_confidence,
        "concepts_demonstrated": question.concepts_demonstrated or question.concept_ok,
        "concept_ok": question.concept_ok or question.concepts_demonstrated,
        "concept_errors": concept_errors,
        "calculation_errors": [
            e.model_dump() if isinstance(e, BaseModel) else e
            for e in question.calculation_errors
        ],
        "diagram_assessment": diagram,
        "requirements": [
            r.model_dump() if isinstance(r, BaseModel) else r
            for r in question.requirements
        ],
        "missing_components": question.missing_components,
        "uncertain_observations": question.uncertain_observations,
        "feedback": question.feedback,
        "needs_teacher_review": question.needs_teacher_review,
        "topics": topics,
        "reference_solution_type": question.reference_solution_type,
        "deterministic_checks": question.deterministic_checks,
        "visual_verification": question.visual_verification,
        "max_marks": question.max_marks,
        "awarded_marks": question.awarded_marks,
        "evaluation_status": question.evaluation_status,
        "marks_authoritative": question.marks_authoritative,
        "canonical_question_id": question.canonical_question_id or question.number,
        "original_question_label": question.original_question_label,
        "parent_question_id": question.parent_question_id,
        "shared_context": question.shared_context,
        "options": question.options,
        "parent_max_marks": question.parent_max_marks,
        "marks_allocation_status": question.marks_allocation_status,
        "question_image_refs": question.question_image_refs,
        "answer_image_refs": question.answer_image_refs,
        "crossed_out_content": question.crossed_out_content,
        "mapping_method": question.mapping_method,
        "visual_verification_used": question.visual_verification_used,
    }
