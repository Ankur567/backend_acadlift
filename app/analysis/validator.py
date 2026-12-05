"""Stage A4: Mandatory extraction and mapping verification gate.

Enforces all 15 structural and provenance invariants before Stage B evaluation
and Stage C learning-profile generation are permitted to execute.
Critical structural failures set evaluation_allowed=False and block authoritative
grading until targeted recovery resolves them or manual review is triggered.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from app.analysis.question_extractor import _detect_mcq_defects
from app.analysis.schemas_v4 import (
    AnswerInventoryV4,
    MappingResultV4,
    MappingValidationReport,
    MarksReconciliation,
    QuestionInventoryV4,
    RecoveryAction,
    ValidationIssue,
    ValidationStatus,
)


def validate_mapping(
    questions: QuestionInventoryV4,
    answers: AnswerInventoryV4,
    mapping: MappingResultV4,
    *,
    question_images_by_name: dict[str, Path] | None = None,
    answer_images_by_name: dict[str, Path] | None = None,
    recovery_actions: list[RecoveryAction] | None = None,
) -> MappingValidationReport:
    """Run all 15 mandatory Stage A4 checks and return a MappingValidationReport."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    q_imgs = question_images_by_name or {}
    a_imgs = answer_images_by_name or {}

    expected_units = {u.canonical_question_id: u for u in questions.assessable_units}
    mapped_by_id: dict[str, list[Any]] = {}
    for mu in mapping.mapped_units:
        mapped_by_id.setdefault(mu.canonical_question_id, []).append(mu)

    # ------------------------------------------------------------------
    # Rule 1 & 2: Question coverage & Subquestion coverage
    # ------------------------------------------------------------------
    missing_qids = [cid for cid in expected_units if cid not in mapped_by_id]
    if missing_qids:
        errors.append(
            ValidationIssue(
                code="MISSING_QUESTION_COVERAGE",
                severity="error",
                rule="question_and_subquestion_coverage",
                message=f"Verified assessable question unit(s) missing from mapping: {', '.join(missing_qids)}.",
                affected_question_ids=missing_qids,
                recommended_recovery="remap_missing_questions",
            )
        )
    extra_qids = [cid for cid in mapped_by_id if cid not in expected_units]
    if extra_qids:
        errors.append(
            ValidationIssue(
                code="UNAUTHORIZED_QUESTION_ID",
                severity="error",
                rule="question_inventory_integrity",
                message=f"Mapping contains question ID(s) not present in verified question inventory: {', '.join(extra_qids)}.",
                affected_question_ids=extra_qids,
                recommended_recovery="rebuild_mapping",
            )
        )
    if not questions.assessable_units:
        errors.append(
            ValidationIssue(
                code="EMPTY_QUESTION_INVENTORY",
                severity="error",
                rule="question_coverage",
                message="Question inventory contains zero assessable units.",
                recommended_recovery="reextract_questions",
            )
        )

    # ------------------------------------------------------------------
    # Rule 3 & 14: Identifier integrity & Question inventory immutability
    # ------------------------------------------------------------------
    computed_hash = questions.compute_immutable_hash()
    if questions.immutable_hash and questions.immutable_hash != computed_hash:
        errors.append(
            ValidationIssue(
                code="QUESTION_INVENTORY_MUTATED",
                severity="error",
                rule="question_inventory_integrity",
                message="Question inventory content hash does not match its sealed immutable_hash.",
                recommended_recovery="reextract_questions",
            )
        )
    if mapping.question_inventory_hash and mapping.question_inventory_hash != computed_hash:
        errors.append(
            ValidationIssue(
                code="MAPPING_INVENTORY_HASH_MISMATCH",
                severity="error",
                rule="question_inventory_integrity",
                message="Mapping references a different question inventory hash than the verified inventory.",
                recommended_recovery="rebuild_mapping",
            )
        )
    for cid, unit in expected_units.items():
        if cid not in mapped_by_id:
            continue
        mu = mapped_by_id[cid][0]
        if (
            mu.original_question_label != unit.original_question_label
            or mu.parent_question_id != unit.parent_question_id
            or mu.max_marks != unit.max_marks
            or mu.question_text_raw != unit.question_text_raw
        ):
            errors.append(
                ValidationIssue(
                    code="IDENTIFIER_OR_TEXT_MODIFIED",
                    severity="error",
                    rule="identifier_integrity",
                    message=f"Mapped unit Q{cid} altered immutable question label, wording, hierarchy, or marks.",
                    affected_question_ids=[cid],
                    recommended_recovery="rebuild_mapping",
                )
            )

    # ------------------------------------------------------------------
    # Rule 4: Answer conservation
    # ------------------------------------------------------------------
    all_answer_ids = {a.answer_id for a in answers.answers}
    mapped_answer_ids = {aid for mu in mapping.mapped_units for aid in mu.answer_ids}
    unmapped_set = set(mapping.unmapped_answers)
    continuation_set = set(mapping.merged_continuations.keys())
    accounted = mapped_answer_ids | unmapped_set | continuation_set
    lost_answers = sorted(all_answer_ids - accounted)
    if lost_answers:
        errors.append(
            ValidationIssue(
                code="LOST_ANSWER_BLOCKS",
                severity="error",
                rule="answer_conservation",
                message=f"Substantive answer block(s) silently lost during mapping: {', '.join(lost_answers)}.",
                affected_answer_ids=lost_answers,
                recommended_recovery="remap_lost_answers",
            )
        )
    if unmapped_set:
        warnings.append(
            ValidationIssue(
                code="UNRESOLVED_ANSWER_BLOCKS",
                severity="warning",
                rule="answer_conservation",
                message=f"{len(unmapped_set)} answer block(s) remain unmapped/unresolved: {', '.join(sorted(unmapped_set))}.",
                affected_answer_ids=sorted(unmapped_set),
                recommended_recovery="visual_resolve_unmapped_answers",
            )
        )

    # ------------------------------------------------------------------
    # Rule 5: Duplicate detection (question IDs & unintended answer reuse)
    # ------------------------------------------------------------------
    dup_qids = [cid for cid, items in mapped_by_id.items() if len(items) > 1]
    if dup_qids:
        errors.append(
            ValidationIssue(
                code="DUPLICATE_QUESTION_ID",
                severity="error",
                rule="duplicate_detection",
                message=f"Duplicate question ID(s) in mapping: {', '.join(dup_qids)}.",
                affected_question_ids=dup_qids,
                recommended_recovery="rebuild_mapping",
            )
        )
    answer_usage = Counter(aid for mu in mapping.mapped_units for aid in mu.answer_ids)
    reused_answers = sorted(aid for aid, cnt in answer_usage.items() if cnt > 1)
    if reused_answers:
        errors.append(
            ValidationIssue(
                code="UNINTENDED_ANSWER_REUSE",
                severity="error",
                rule="duplicate_detection",
                message=f"Answer block(s) assigned to multiple questions simultaneously: {', '.join(reused_answers)}.",
                affected_answer_ids=reused_answers,
                recommended_recovery="resolve_duplicate_answer_assignment",
            )
        )

    # ------------------------------------------------------------------
    # Rule 6: Answer-state consistency
    # ------------------------------------------------------------------
    for mu in mapping.mapped_units:
        has_text = bool((mu.answer_text_final or mu.visual_transcription or mu.answer_text_raw).strip())
        has_math = bool(mu.math_expressions)
        has_ans_img = bool(mu.answer_image_assets)
        has_crossed = bool(mu.crossed_out_content)

        if mu.answer_state in {"answered", "partially_answered"} and not (has_text or has_math or has_ans_img):
            errors.append(
                ValidationIssue(
                    code="ANSWERED_WITHOUT_EVIDENCE",
                    severity="error",
                    rule="answer_state_consistency",
                    message=f"Q{mu.canonical_question_id} marked '{mu.answer_state}' but has no answer text, math, or student image evidence.",
                    affected_question_ids=[mu.canonical_question_id],
                    affected_answer_ids=list(mu.answer_ids),
                    recommended_recovery="verify_answer_evidence",
                )
            )
        if mu.answer_state == "diagram_only" and not has_ans_img:
            errors.append(
                ValidationIssue(
                    code="DIAGRAM_ONLY_WITHOUT_IMAGE",
                    severity="error",
                    rule="answer_state_consistency",
                    message=f"Q{mu.canonical_question_id} marked 'diagram_only' without associated answer image assets.",
                    affected_question_ids=[mu.canonical_question_id],
                    recommended_recovery="recover_missing_image_crop",
                )
            )
        if mu.answer_state == "crossed_out" and not (has_crossed or has_text):
            warnings.append(
                ValidationIssue(
                    code="CROSSED_OUT_WITHOUT_RECORD",
                    severity="warning",
                    rule="answer_state_consistency",
                    message=f"Q{mu.canonical_question_id} marked 'crossed_out' with no preserved crossed-out text.",
                    affected_question_ids=[mu.canonical_question_id],
                )
            )

    # ------------------------------------------------------------------
    # Rule 7: Unanswered-state verification
    # ------------------------------------------------------------------
    for mu in mapping.mapped_units:
        if mu.answer_state == "not_answered" and mu.answer_ids:
            errors.append(
                ValidationIssue(
                    code="NOT_ANSWERED_HAS_LINKED_ANSWERS",
                    severity="error",
                    rule="unanswered_state_verification",
                    message=f"Q{mu.canonical_question_id} marked 'not_answered' despite linked answer IDs {mu.answer_ids}.",
                    affected_question_ids=[mu.canonical_question_id],
                    affected_answer_ids=list(mu.answer_ids),
                    recommended_recovery="reconcile_answer_state",
                )
            )

    # ------------------------------------------------------------------
    # Rule 8: Marks reconciliation (NEVER falsely reconciled when computed is None!)
    # ------------------------------------------------------------------
    parent_breakdown: dict[str, float | None] = {}
    computed_total = 0.0
    any_parent_marks = False
    derivation: list[str] = []
    if questions.sections:
        for sec in questions.sections:
            sec_id = sec.get("section_id") or "?"
            sec_qids = sec.get("question_ids") or []
            sec_mpq = sec.get("marks_per_question")
            sec_comp = sec.get("computed_section_marks")
            req_cnt = sec.get("required_attempt_count")
            if sec_comp is not None:
                if req_cnt is not None and req_cnt < len(sec_qids):
                    derivation.append(
                        f"Section {sec_id}: attempt any {req_cnt} of {len(sec_qids)} × {sec_mpq} = {sec_comp}"
                    )
                else:
                    derivation.append(
                        f"Section {sec_id}: {len(sec_qids)} parent(s) × {sec_mpq} = {sec_comp}"
                    )
    seen_choice_groups: set[str] = set()
    for pq in questions.parent_questions:
        parent_breakdown[pq.canonical_question_id] = pq.max_marks
        if pq.is_optional and not pq.choice_group_id:
            continue
        if pq.choice_group_id:
            if pq.choice_group_id in seen_choice_groups:
                continue
            seen_choice_groups.add(pq.choice_group_id)
        if pq.max_marks is not None:
            computed_total += pq.max_marks
            any_parent_marks = True

    computed_val = (
        round(float(questions.computed_max_marks), 2)
        if questions.computed_max_marks is not None
        else (round(computed_total, 2) if any_parent_marks else None)
    )
    declared_val = questions.declared_max_marks
    discrepancy: float | None = None
    reconciled = False
    reconciliation_status: str = "not_verifiable"
    marks_notes: list[str] = []

    if declared_val is not None and computed_val is not None:
        discrepancy = round(computed_val - declared_val, 2)
        derivation.append(f"Total computed = {computed_val} vs Declared = {declared_val} (diff={discrepancy})")
        if abs(discrepancy) <= 0.01:
            reconciled = True
            reconciliation_status = "reconciled"
        else:
            reconciled = False
            reconciliation_status = "mismatch"
            marks_notes.append(
                f"Computed parent marks ({computed_val}) != declared max marks ({declared_val})."
            )
            warnings.append(
                ValidationIssue(
                    code="MARKS_RECONCILIATION_MISMATCH",
                    severity="warning",
                    rule="marks_reconciliation",
                    message=marks_notes[-1],
                    recommended_recovery="verify_question_marks",
                )
            )
    elif declared_val is not None and computed_val is None:
        reconciled = False
        reconciliation_status = "not_verifiable"
        marks_notes.append(
            f"Declared max marks ({declared_val}) found, but computed_parent_marks is None; marks reconciliation is NOT verifiable."
        )
        warnings.append(
            ValidationIssue(
                code="MARKS_NOT_VERIFIABLE",
                severity="warning",
                rule="marks_reconciliation",
                message=marks_notes[-1],
                recommended_recovery="verify_question_marks",
            )
        )
    else:
        reconciled = False
        reconciliation_status = "not_verifiable"
        marks_notes.append("No explicit declared/computed marks pair found in question paper.")

    marks_reconciliation = MarksReconciliation(
        declared_max_marks=declared_val,
        computed_parent_marks=computed_val,
        parent_marks_breakdown=parent_breakdown,
        reconciled=reconciled,
        reconciliation_status=reconciliation_status,  # type: ignore[arg-type]
        discrepancy=discrepancy,
        derivation=derivation,
        notes=marks_notes,
    )

    # ------------------------------------------------------------------
    # Rule 8b (V4.2): Structural hygiene (MCQ misclassification & section leakage)
    # ------------------------------------------------------------------
    sec_by_id = {str(s.get("section_id")): s for s in (questions.sections or []) if isinstance(s, dict)}
    for pq in questions.parent_questions:
        sec_info = sec_by_id.get(str(pq.section_id)) if pq.section_id else None
        if (
            sec_info
            and sec_info.get("question_type_hint") == "mcq"
            and pq.question_type == "multipart"
            and len(pq.subquestions) >= 3
            and all(sq.split(".")[-1] in {"a", "b", "c", "d", "e"} for sq in pq.subquestions)
        ):
            errors.append(
                ValidationIssue(
                    code="MCQ_OPTIONS_MISCLASSIFIED_AS_SUBQUESTIONS",
                    severity="error",
                    rule="structural_integrity",
                    message=f"Q{pq.canonical_question_id} in MCQ section {pq.section_id} had its options split into subquestions {pq.subquestions}.",
                    affected_question_ids=[pq.canonical_question_id] + list(pq.subquestions),
                    recommended_recovery="re_extract_question_structure",
                )
            )
    for unit in questions.assessable_units:
        utxt = unit.question_text_verified or unit.question_text_raw or ""
        if re.search(r"(?:\\section\*?\{|^\s*Section\s*[-:.]?\s*[A-Z]\b)", utxt, re.IGNORECASE | re.MULTILINE):
            warnings.append(
                ValidationIssue(
                    code="SECTION_HEADING_LEAKED_INTO_QUESTION",
                    severity="warning",
                    rule="structural_integrity",
                    message=f"Q{unit.canonical_question_id} text appears to contain a leaked section heading.",
                    affected_question_ids=[unit.canonical_question_id],
                    recommended_recovery="re_extract_question_structure",
                )
            )

    # ------------------------------------------------------------------
    # Rule 9: MCQ completeness
    # ------------------------------------------------------------------
    for unit in questions.assessable_units:
        if unit.question_type == "mcq":
            defects = _detect_mcq_defects(unit.options)
            if defects:
                warnings.append(
                    ValidationIssue(
                        code="INCOMPLETE_MCQ_OPTIONS",
                        severity="warning",
                        rule="mcq_completeness",
                        message=f"Q{unit.canonical_question_id}: {'; '.join(defects)}",
                        affected_question_ids=[unit.canonical_question_id],
                        recommended_recovery="visual_verify_mcq_options",
                    )
                )
        if unit.requires_visual_verification:
            warnings.append(
                ValidationIssue(
                    code="QUESTION_REQUIRES_VISUAL_VERIFICATION",
                    severity="warning",
                    rule="mcq_completeness",
                    message=f"Q{unit.canonical_question_id} still flagged for visual verification: {'; '.join(unit.visual_verification_reasons)}",
                    affected_question_ids=[unit.canonical_question_id],
                    recommended_recovery="visual_verify_question",
                )
            )

    # ------------------------------------------------------------------
    # Rule 10: Image association & existence
    # ------------------------------------------------------------------
    if q_imgs or a_imgs:
        for mu in mapping.mapped_units:
            for ref in mu.question_image_assets:
                if q_imgs and ref not in q_imgs:
                    warnings.append(
                        ValidationIssue(
                            code="MISSING_QUESTION_IMAGE_ASSET",
                            severity="warning",
                            rule="image_association",
                            message=f"Q{mu.canonical_question_id} references question image '{ref}' not found in question image pack.",
                            affected_question_ids=[mu.canonical_question_id],
                            recommended_recovery="recover_missing_image_crop",
                        )
                    )
            for ref in mu.answer_image_assets:
                if a_imgs and ref not in a_imgs:
                    warnings.append(
                        ValidationIssue(
                            code="MISSING_ANSWER_IMAGE_ASSET",
                            severity="warning",
                            rule="image_association",
                            message=f"Q{mu.canonical_question_id} references answer image '{ref}' not found in answer image pack.",
                            affected_question_ids=[mu.canonical_question_id],
                            recommended_recovery="recover_missing_image_crop",
                        )
                    )

    # ------------------------------------------------------------------
    # Rule 11 & 12: Independent provenance & source integrity
    # ------------------------------------------------------------------
    for mu in mapping.mapped_units:
        if not mu.question_source_regions and not mu.question_line_ids and not mu.question_page_numbers:
            warnings.append(
                ValidationIssue(
                    code="MISSING_QUESTION_PROVENANCE",
                    severity="warning",
                    rule="provenance",
                    message=f"Q{mu.canonical_question_id} lacks question-paper provenance (pages/lines/regions).",
                    affected_question_ids=[mu.canonical_question_id],
                )
            )
        if mu.answer_state != "not_answered" and not (
            mu.answer_source_regions or mu.answer_line_ids or mu.answer_page_numbers
        ):
            warnings.append(
                ValidationIssue(
                    code="MISSING_ANSWER_PROVENANCE",
                    severity="warning",
                    rule="provenance",
                    message=f"Q{mu.canonical_question_id} has student answer state '{mu.answer_state}' without answer-script provenance.",
                    affected_question_ids=[mu.canonical_question_id],
                    affected_answer_ids=list(mu.answer_ids),
                )
            )

    # ------------------------------------------------------------------
    # Rule 13: Mapping version consistency
    # ------------------------------------------------------------------
    if mapping.question_inventory_version != questions.version:
        errors.append(
            ValidationIssue(
                code="QUESTION_VERSION_MISMATCH",
                severity="error",
                rule="mapping_consistency",
                message=(
                    f"Mapping references question_inventory_version={mapping.question_inventory_version}, "
                    f"expected {questions.version}."
                ),
                recommended_recovery="rebuild_mapping",
            )
        )
    if mapping.answer_inventory_version != answers.version:
        errors.append(
            ValidationIssue(
                code="ANSWER_VERSION_MISMATCH",
                severity="error",
                rule="mapping_consistency",
                message=(
                    f"Mapping references answer_inventory_version={mapping.answer_inventory_version}, "
                    f"expected {answers.version}."
                ),
                recommended_recovery="rebuild_mapping",
            )
        )

    # ------------------------------------------------------------------
    # Rule 15: Uncertainty propagation (check pending answer visual flags)
    # ------------------------------------------------------------------
    for ans in answers.answers:
        if ans.requires_visual_verification and not ans.visual_verification_used:
            warnings.append(
                ValidationIssue(
                    code="ANSWER_REQUIRES_VISUAL_VERIFICATION",
                    severity="warning",
                    rule="uncertainty_propagation",
                    message=f"Answer {ans.answer_id} (Q{ans.normalized_question_label or '?'}) flagged for visual verification: {'; '.join(ans.visual_verification_reasons)}",
                    affected_answer_ids=[ans.answer_id],
                    recommended_recovery="visual_verify_answer",
                )
            )

    affected_q = sorted({qid for issue in errors + warnings for qid in issue.affected_question_ids})
    affected_a = sorted({aid for issue in errors + warnings for aid in issue.affected_answer_ids})

    unresolved_items: list[dict[str, Any]] = []
    for aid in mapping.unmapped_answers:
        unresolved_items.append({"type": "unmapped_answer", "answer_id": aid})
    for mu in mapping.mapped_units:
        if mu.requires_review or mu.answer_state in {"unreadable", "uncertain"}:
            unresolved_items.append(
                {
                    "type": "unit_requires_review",
                    "question_id": mu.canonical_question_id,
                    "answer_state": mu.answer_state,
                    "reasons": mu.uncertainty_reasons,
                }
            )

    attempted_count = sum(
        1 for mu in mapping.mapped_units if mu.answer_state not in {"not_answered", "crossed_out"}
    )
    crossed_count = sum(1 for mu in mapping.mapped_units if mu.answer_state == "crossed_out")
    unanswered_count = sum(1 for mu in mapping.mapped_units if mu.answer_state == "not_answered")
    conservation_rate = (
        round((len(all_answer_ids) - len(lost_answers)) / len(all_answer_ids), 4)
        if all_answer_ids
        else 1.0
    )

    substantive_answers = [
        a for a in answers.answers
        if a.answer_state != "crossed_out" and (a.answer_text_final.strip() or a.image_assets)
    ]
    mapped_substantive = [a for a in substantive_answers if a.answer_id in mapped_answer_ids]
    unresolved_substantive = [a for a in substantive_answers if a.answer_id in unmapped_set]
    mapped_substantive_rate = (
        round(len(mapped_substantive) / len(substantive_answers), 4)
        if substantive_answers
        else 1.0
    )

    # CRITICAL V4.2 FAIL-SAFE: Large unresolved substantive answer ratio MUST NOT silently pass!
    if len(unresolved_substantive) >= 2 or (substantive_answers and mapped_substantive_rate < 0.80):
        errors.append(
            ValidationIssue(
                code="HIGH_UNMAPPED_SUBSTANTIVE_ANSWERS",
                severity="error",
                rule="answer_mapping_completeness",
                message=(
                    f"{len(unresolved_substantive)}/{len(substantive_answers)} substantive student answer blocks "
                    f"remain unmapped (mapped_substantive_rate={mapped_substantive_rate:.1%})."
                ),
                affected_answer_ids=[a.answer_id for a in unresolved_substantive],
                recommended_recovery="visual_resolve_unmapped_answers",
            )
        )

    coverage_metrics = {
        "parent_question_count": len(questions.parent_questions),
        "assessable_unit_count": len(questions.assessable_units),
        "mapped_unit_count": len(mapping.mapped_units),
        "extracted_answer_block_count": len(answers.answers),
        "substantive_answer_count": len(substantive_answers),
        "mapped_substantive_count": len(mapped_substantive),
        "unresolved_substantive_count": len(unresolved_substantive),
        "mapped_substantive_rate": mapped_substantive_rate,
        "attempted_unit_count": attempted_count,
        "crossed_out_unit_count": crossed_count,
        "unanswered_unit_count": unanswered_count,
        "verified_unanswered_count": sum(1 for mu in mapping.mapped_units if mu.answer_presence_state == "verified_unanswered"),
        "absence_unverified_count": sum(1 for mu in mapping.mapped_units if mu.answer_presence_state == "absence_unverified"),
        "unmapped_answer_count": len(mapping.unmapped_answers),
        "lost_answer_count": len(lost_answers),
        "answer_conservation_rate": conservation_rate,
        "mapping_method_distribution": dict(mapping.strategy_summary),
    }

    # Determine validation_status and evaluation_allowed gate
    recoverable_warning_codes = {
        "INCOMPLETE_MCQ_OPTIONS",
        "QUESTION_REQUIRES_VISUAL_VERIFICATION",
        "ANSWER_REQUIRES_VISUAL_VERIFICATION",
        "MISSING_QUESTION_IMAGE_ASSET",
        "MISSING_ANSWER_IMAGE_ASSET",
        "UNRESOLVED_ANSWER_BLOCKS",
    }
    has_recoverable_warnings = any(w.code in recoverable_warning_codes for w in warnings)

    if errors:
        status: ValidationStatus = "recovery_required" if any(e.recommended_recovery for e in errors) else "failed"
        eval_allowed = False
    elif has_recoverable_warnings:
        status = "passed_with_warnings"
        eval_allowed = True
    elif warnings:
        status = "passed_with_warnings"
        eval_allowed = True
    else:
        status = "passed"
        eval_allowed = True

    return MappingValidationReport(
        validation_status=status,
        evaluation_allowed=eval_allowed,
        question_inventory_version=questions.version,
        answer_inventory_version=answers.version,
        mapping_version=mapping.mapping_version,
        errors=errors,
        warnings=warnings,
        affected_question_ids=affected_q,
        affected_answer_ids=affected_a,
        recovery_actions=list(recovery_actions or []),
        unresolved_items=unresolved_items,
        coverage_metrics=coverage_metrics,
        marks_reconciliation=marks_reconciliation,
    )


def validate_multidimensional(
    questions: QuestionInventoryV4,
    answers: AnswerInventoryV4,
    mapping: MappingResultV4,
    structural_report: MappingValidationReport,
    evidence_by_qid: dict[str, Any],
) -> Any:
    """V4.1 Multidimensional Stage A4 validation with question-level gating (Section 8).

    Evaluates structural, mapping, question completeness, answer conservation,
    evidence integrity, transcription fidelity, correction reconciliation, and
    answer-state correctness independently so a single ambiguous handwritten word
    does not unnecessarily block unaffected questions while flagging the exam provisional.
    """
    from app.analysis.schemas_v4_1 import (
        DimensionValidationState,
        EvaluationReadiness,
        MultidimensionalValidationReport,
        QuestionReadinessState,
        QuestionValidationOutcome,
    )

    extra_warnings: list[ValidationIssue] = []
    extra_errors: list[ValidationIssue] = []

    err_rules = {e.rule for e in structural_report.errors}
    warn_rules = {w.rule for w in structural_report.warnings}

    def _dim_state(rules: set[str]) -> DimensionValidationState:
        if err_rules & rules:
            return "failed"
        if warn_rules & rules:
            return "passed_with_warnings"
        return "passed"

    structural_dim = _dim_state({"question_inventory_integrity", "identifier_integrity", "duplicate_detection", "mapping_consistency"})
    mapping_dim = _dim_state({"question_and_subquestion_coverage", "question_coverage", "duplicate_detection", "mapping_consistency"})
    q_comp_dim = _dim_state({"mcq_completeness", "marks_reconciliation", "question_coverage"})
    a_cons_dim = _dim_state({"answer_conservation"})
    ev_dim = _dim_state({"image_association", "provenance"})

    transcription_dim: DimensionValidationState = "passed"
    correction_dim: DimensionValidationState = "passed"
    answer_state_dim: DimensionValidationState = "passed"

    question_outcomes: dict[str, QuestionValidationOutcome] = {}
    affected_qids: set[str] = set(structural_report.affected_question_ids)

    for mu in mapping.mapped_units:
        qid = mu.canonical_question_id
        ev = evidence_by_qid.get(qid)
        reasons: list[str] = []

        q_struct: DimensionValidationState = (
            "failed"
            if any(qid in e.affected_question_ids for e in structural_report.errors)
            else ("passed_with_warnings" if any(qid in w.affected_question_ids for w in structural_report.warnings) else "passed")
        )
        q_map: DimensionValidationState = "review_required" if mu.requires_review else "passed"
        q_ev: DimensionValidationState = "passed"
        q_trans: DimensionValidationState = "passed"
        q_corr: DimensionValidationState = "passed"
        q_astate: DimensionValidationState = "passed"

        v_state = ev.verification_state if ev is not None else "not_required"
        eff_answer_state = ev.answer_state if ev is not None else mu.answer_state

        if ev is not None:
            # Verify immutable evidence hash integrity
            if ev.answer_evidence_hash and ev.answer_evidence_hash != ev.compute_evidence_hash():
                q_ev = "failed"
                ev_dim = "failed"
                msg = f"Q{qid}: AnswerEvidenceRecord hash mismatch (evidence mutated after sealing)."
                reasons.append(msg)
                extra_errors.append(
                    ValidationIssue(
                        code="ANSWER_EVIDENCE_HASH_MISMATCH",
                        severity="error",
                        rule="evidence_integrity",
                        message=msg,
                        affected_question_ids=[qid],
                    )
                )

            # Check correction reconciliation status
            bad_corrs = [
                c for c in ev.correction_events if c.reconciliation_status in {"contradiction", "ambiguous"}
            ]
            if bad_corrs:
                q_corr = "review_required"
                correction_dim = "review_required"
                for bc in bad_corrs:
                    reasons.append(
                        bc.uncertainty_reason
                        or f"Unreconciled correction '{bc.original_text}' -> '{bc.replacement_text}'."
                    )
                extra_warnings.append(
                    ValidationIssue(
                        code="CORRECTION_RECONCILIATION_REVIEW_REQUIRED",
                        severity="warning",
                        rule="correction_reconciliation",
                        message=f"Q{qid}: {reasons[-1]}",
                        affected_question_ids=[qid],
                    )
                )

            # Check transcription verification state
            if v_state in {"conflicting_evidence", "failed", "manual_review_required"}:
                q_trans = "review_required"
                transcription_dim = "review_required"
                reasons.extend(ev.uncertainty_reasons[:2] or [f"Transcription verification_state={v_state}."])
                extra_warnings.append(
                    ValidationIssue(
                        code="TRANSCRIPTION_REVIEW_REQUIRED",
                        severity="warning",
                        rule="transcription_fidelity",
                        message=f"Q{qid}: Transcription requires review (state={v_state}).",
                        affected_question_ids=[qid],
                    )
                )
            elif v_state == "ambiguous":
                q_trans = "review_required"
                if transcription_dim != "failed":
                    transcription_dim = "review_required"
                reasons.extend(ev.uncertainty_reasons[:2] or ["Ambiguous handwriting requires review."])
                extra_warnings.append(
                    ValidationIssue(
                        code="TRANSCRIPTION_AMBIGUOUS",
                        severity="warning",
                        rule="transcription_fidelity",
                        message=f"Q{qid}: Ambiguous transcription or answer state.",
                        affected_question_ids=[qid],
                    )
                )

            # Answer-state correctness check
            if eff_answer_state in {"unreadable", "uncertain"} or (
                ev.confidence_breakdown.answer_state.level in {"low", "uncertain"}
            ):
                q_astate = "review_required"
                answer_state_dim = "review_required"
                reasons.append(
                    f"Answer state '{eff_answer_state}' has low/uncertain confidence and requires review."
                )

        # Per-question evaluation readiness (question-level gating!)
        if q_struct == "failed" or q_ev == "failed":
            readiness: QuestionReadinessState = "blocked_review_required"
            affected_qids.add(qid)
        elif eff_answer_state == "not_answered":
            readiness = "unanswered"
        elif eff_answer_state == "crossed_out":
            readiness = "crossed_out"
        elif q_trans == "review_required" or q_corr == "review_required" or q_astate == "review_required" or q_map == "review_required":
            if v_state in {"conflicting_evidence", "failed"} or eff_answer_state == "unreadable":
                readiness = "blocked_review_required"
            else:
                readiness = "provisional_review_required"
            affected_qids.add(qid)
        else:
            readiness = "ready"

        question_outcomes[qid] = QuestionValidationOutcome(
            question_id=qid,
            structural_status=q_struct,
            mapping_status=q_map,
            evidence_status=q_ev,
            transcription_status=q_trans,
            correction_status=q_corr,
            answer_state_status=q_astate,
            readiness=readiness,
            verification_state=v_state,
            reasons=list(dict.fromkeys(reasons)),
        )

    all_errors = list(structural_report.errors) + extra_errors
    all_warnings = list(structural_report.warnings) + extra_warnings

    # Examination-level evaluation_readiness
    if not structural_report.evaluation_allowed or all_errors:
        eval_readiness: EvaluationReadiness = "blocked"
        eval_allowed = False
        is_provisional = True
    elif any(
        o.readiness in {"provisional_review_required", "blocked_review_required"}
        for o in question_outcomes.values()
    ):
        eval_readiness = "partially_ready"
        eval_allowed = True  # Unaffected questions proceed; affected units gated individually!
        is_provisional = True
    elif all_warnings:
        eval_readiness = "ready"
        eval_allowed = True
        is_provisional = True
    else:
        eval_readiness = "ready"
        eval_allowed = True
        is_provisional = False

    return MultidimensionalValidationReport(
        structural_validation=structural_dim,
        mapping_validation=mapping_dim,
        question_completeness_validation=q_comp_dim,
        answer_conservation_validation=a_cons_dim,
        evidence_validation=ev_dim,
        transcription_validation=transcription_dim,
        correction_reconciliation_validation=correction_dim,
        answer_state_validation=answer_state_dim,
        evaluation_readiness=eval_readiness,
        evaluation_allowed=eval_allowed,
        is_provisional=is_provisional,
        affected_question_ids=sorted(affected_qids),
        question_outcomes=question_outcomes,
        errors=all_errors,
        warnings=all_warnings,
        coverage_metrics={
            **structural_report.coverage_metrics,
            "ready_for_evaluation_count": sum(1 for o in question_outcomes.values() if o.readiness == "ready"),
            "provisional_review_count": sum(1 for o in question_outcomes.values() if o.readiness == "provisional_review_required"),
            "blocked_review_count": sum(1 for o in question_outcomes.values() if o.readiness == "blocked_review_required"),
            "crossed_out_verified_count": sum(1 for o in question_outcomes.values() if o.readiness == "crossed_out"),
            "unanswered_verified_count": sum(1 for o in question_outcomes.values() if o.readiness == "unanswered"),
        },
    )


def build_evaluation_readiness_decision(
    *,
    questions: QuestionInventoryV4,
    answers: AnswerInventoryV4,
    mapping: MappingResultV4,
    validation: MappingValidationReport,
) -> Any:
    """Build V4.2 fail-safe EvaluationReadinessDecision gating downstream evaluation & learning profile publication."""
    from app.analysis.schemas_v4_2 import EvaluationReadinessDecision

    err_codes = {e.code for e in validation.errors}
    warn_codes = {w.code for w in validation.warnings}
    blocking_reasons: list[str] = []
    warnings_list: list[str] = [w.message for w in validation.warnings]

    # 1. Structural validation
    if {"MCQ_OPTIONS_MISCLASSIFIED_AS_SUBQUESTIONS", "EMPTY_QUESTION_INVENTORY", "DUPLICATE_QUESTION_ID"} & err_codes:
        struct_status = "failed"
        blocking_reasons.extend(e.message for e in validation.errors if e.rule in {"structural_integrity", "question_completeness"})
    elif "SECTION_HEADING_LEAKED_INTO_QUESTION" in warn_codes:
        struct_status = "passed_with_warnings"
    else:
        struct_status = "passed"

    # 2. Question completeness
    unverified_corrupt = [
        u.canonical_question_id
        for u in questions.assessable_units
        if isinstance(u.evidence_characteristics, dict)
        and u.evidence_characteristics.get("question_fidelity") == "corrupted_ocr_suspected"
    ]
    if unverified_corrupt:
        q_comp = "recovery_required"
        warnings_list.append(f"Corrupted math/question OCR still unverified on Q{', Q'.join(unverified_corrupt)}.")
    elif {"INCOMPLETE_MCQ_OPTIONS", "QUESTION_REQUIRES_VISUAL_VERIFICATION"} & warn_codes:
        q_comp = "passed_with_warnings"
    else:
        q_comp = "passed"

    # 3. Marks reconciliation status
    marks_status = validation.marks_reconciliation.reconciliation_status

    # 4. Mapping validation
    unmapped_substantive = int(validation.coverage_metrics.get("unresolved_substantive_count") or 0)
    mapped_rate = float(validation.coverage_metrics.get("mapped_substantive_rate", 1.0))
    if "HIGH_UNMAPPED_SUBSTANTIVE_ANSWERS" in err_codes or "LOST_ANSWER_BLOCKS" in err_codes:
        map_status = "failed"
        blocking_reasons.extend(
            e.message for e in validation.errors if e.code in {"HIGH_UNMAPPED_SUBSTANTIVE_ANSWERS", "LOST_ANSWER_BLOCKS"}
        )
    elif unmapped_substantive > 0 or mapped_rate < 1.0:
        map_status = "passed_with_warnings"
    else:
        map_status = "passed"

    # Eligible vs blocked question IDs
    eligible_qids: list[str] = []
    blocked_qids: list[str] = []
    for mu in mapping.mapped_units:
        qid = mu.canonical_question_id
        if struct_status == "failed" or map_status == "failed":
            blocked_qids.append(qid)
        elif mu.answer_presence_state == "absence_unverified":
            blocked_qids.append(qid)
        else:
            eligible_qids.append(qid)

    if struct_status == "failed" or map_status == "failed" or not validation.evaluation_allowed:
        readiness = "blocked_structural_failure"
        eval_allowed = False
        publish_profile = False
    elif blocked_qids:
        readiness = "partial_evaluation_only"
        eval_allowed = True
        publish_profile = False
    elif warnings_list or q_comp != "passed" or marks_status == "mismatch":
        readiness = "ready_with_review_items"
        eval_allowed = True
        publish_profile = True
    else:
        readiness = "ready"
        eval_allowed = True
        publish_profile = True

    return EvaluationReadinessDecision(
        evaluation_readiness=readiness,  # type: ignore[arg-type]
        evaluation_allowed=eval_allowed,
        publish_learning_profile=publish_profile,
        structural_validation=struct_status,  # type: ignore[arg-type]
        question_completeness_validation=q_comp,  # type: ignore[arg-type]
        marks_reconciliation_status=marks_status,
        mapping_validation=map_status,  # type: ignore[arg-type]
        eligible_question_ids=eligible_qids,
        blocked_question_ids=blocked_qids,
        blocking_reasons=list(dict.fromkeys(blocking_reasons)),
        warnings=list(dict.fromkeys(warnings_list)),
    )
