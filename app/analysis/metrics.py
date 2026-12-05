"""Reusable operational metrics, evidence manifest builder, and ground-truth regression scorer.

Important:
- Operational metrics are computed generically for every examination run.
- Ground-truth precision/recall/accuracy metrics are computed ONLY when an explicit,
  manually verified ground-truth specification is supplied (never fabricated).
"""

from __future__ import annotations

from typing import Any

from app.analysis.schemas_v4 import (
    AnswerInventoryV4,
    MappingResultV4,
    MappingValidationReport,
    QuestionInventoryV4,
)


def compute_operational_metrics(
    *,
    questions: QuestionInventoryV4,
    answers: AnswerInventoryV4,
    mapping: MappingResultV4,
    validation: MappingValidationReport,
    recovery_history: list[dict[str, Any]],
    model_calls: list[dict[str, Any]],
    stage_timings_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute generic operational quality, cost, latency, and coverage metrics."""
    assessable = questions.assessable_units
    mcqs = [u for u in assessable if u.question_type == "mcq"]
    complete_mcqs = [
        u
        for u in mcqs
        if len(u.options) >= 4 and all(o.is_complete for o in u.options)
    ]

    units_with_q_prov = sum(
        1 for u in mapping.mapped_units if u.question_page_numbers or u.question_line_ids
    )
    attempted_units = [
        u for u in mapping.mapped_units if u.answer_state != "not_answered"
    ]
    attempted_with_a_prov = sum(
        1 for u in attempted_units if u.answer_page_numbers or u.answer_line_ids
    )

    total_tokens = {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
    total_cost = 0.0
    visual_calls = 0
    for call in model_calls:
        if "visual" in str(call.get("stage") or ""):
            visual_calls += 1
        usage = call.get("usage") or {}
        for k in ("inputTokens", "outputTokens", "totalTokens"):
            try:
                total_tokens[k] += int(usage.get(k) or 0)
            except (TypeError, ValueError):
                pass
        if call.get("estimated_cost_usd") is not None:
            total_cost += float(call["estimated_cost_usd"])

    total_answers = len(answers.answers)
    lost_answers = validation.coverage_metrics.get("lost_answer_count", 0)
    conservation_rate = (
        round((total_answers - lost_answers) / total_answers, 4) if total_answers else 1.0
    )

    recovery_attempts = sum(
        1 for h in recovery_history if h.get("status") != "no_recovery_required"
    )
    recovery_succeeded = (
        recovery_attempts > 0 and validation.evaluation_allowed and not validation.errors
    )

    return {
        "question_inventory_counts": {
            "parent_questions": len(questions.parent_questions),
            "assessable_units": len(assessable),
            "explicit_subquestions": sum(1 for u in assessable if u.parent_question_id is not None),
            "declared_max_marks": questions.declared_max_marks,
            "computed_max_marks": questions.computed_max_marks,
        },
        "answer_inventory_counts": {
            "extracted_answer_blocks": total_answers,
            "non_answer_blocks": len(answers.non_answer_blocks),
            "unmapped_answers": len(mapping.unmapped_answers),
            "lost_answers": lost_answers,
            "answer_conservation_rate": conservation_rate,
        },
        "mapping_method_distribution": dict(mapping.strategy_summary),
        "answer_state_distribution": _count_states(mapping),
        "evidence_coverage": {
            "question_provenance_rate": round(units_with_q_prov / max(len(mapping.mapped_units), 1), 4),
            "answer_provenance_rate": round(attempted_with_a_prov / max(len(attempted_units), 1), 4),
        },
        "mcq_option_completeness": {
            "total_mcqs": len(mcqs),
            "complete_mcqs": len(complete_mcqs),
            "completeness_rate": round(len(complete_mcqs) / len(mcqs), 4) if mcqs else None,
        },
        "validation": {
            "status": validation.validation_status,
            "evaluation_allowed": validation.evaluation_allowed,
            "error_count": len(validation.errors),
            "warning_count": len(validation.warnings),
            "validation_failure_rate": 0.0 if validation.evaluation_allowed else 1.0,
        },
        "recovery": {
            "attempts": recovery_attempts,
            "succeeded": recovery_succeeded,
            "actions_count": len(validation.recovery_actions),
        },
        "model_usage": {
            "invocation_count": len(model_calls),
            "visual_verification_calls": visual_calls,
            "tokens": total_tokens,
            "estimated_cost_usd": round(total_cost, 6),
        },
        "stage_timings_ms": dict(stage_timings_ms or {}),
    }


def _count_states(mapping: MappingResultV4) -> dict[str, int]:
    counts: dict[str, int] = {}
    for u in mapping.mapped_units:
        counts[u.answer_state] = counts.get(u.answer_state, 0) + 1
    return counts


def build_evidence_manifest(
    *,
    questions: QuestionInventoryV4,
    answers: AnswerInventoryV4,
    mapping: MappingResultV4,
) -> dict[str, Any]:
    """Produce an inspectable per-unit evidence manifest linking Q & A regions independently."""
    q_asset_by_name = {a.storage_reference.split("/")[-1]: a.model_dump() for a in questions.image_assets}
    a_asset_by_name = {a.storage_reference.split("/")[-1]: a.model_dump() for a in answers.image_assets}
    entries: list[dict[str, Any]] = []
    for u in mapping.mapped_units:
        entries.append(
            {
                "question_id": u.canonical_question_id,
                "original_question_label": u.original_question_label,
                "parent_question_id": u.parent_question_id,
                "mapping_method": u.mapping_method,
                "answer_state": u.answer_state,
                "visual_verification_used": u.visual_verification_used,
                "question_evidence": {
                    "pages": u.question_page_numbers,
                    "line_ids": u.question_line_ids,
                    "source_regions": [r.model_dump() for r in u.question_source_regions],
                    "image_assets": [
                        q_asset_by_name.get(ref, {"source_reference": ref})
                        for ref in u.question_image_assets
                    ],
                },
                "answer_evidence": {
                    "answer_ids": u.answer_ids,
                    "pages": u.answer_page_numbers,
                    "line_ids": u.answer_line_ids,
                    "source_regions": [r.model_dump() for r in u.answer_source_regions],
                    "image_assets": [
                        a_asset_by_name.get(ref, {"source_reference": ref})
                        for ref in u.answer_image_assets
                    ],
                    "crossed_out_content": u.crossed_out_content,
                    "corrections": [c.model_dump() for c in u.corrections],
                    "teacher_annotations_isolated": [t.model_dump() for t in u.teacher_annotations],
                },
                "mapping_evidence": u.mapping_evidence,
                "uncertainty_reasons": u.uncertainty_reasons,
            }
        )
    return {
        "schema_version": mapping.schema_version,
        "question_inventory_version": mapping.question_inventory_version,
        "answer_inventory_version": mapping.answer_inventory_version,
        "mapping_version": mapping.mapping_version,
        "entries": entries,
    }


def score_against_ground_truth(
    *,
    ground_truth: dict[str, Any],
    baseline_mapping: dict[str, Any] | None,
    questions: QuestionInventoryV4,
    mapping: MappingResultV4,
    validation: MappingValidationReport,
) -> dict[str, Any]:
    """Compare new mapping vs baseline against a manually verified ground-truth fixture."""
    expected_units = ground_truth["expected_units"]
    expected_parents = set(ground_truth["expected_parent_ids"])
    expected_ids = [item["question_id"] for item in expected_units]
    expected_id_set = set(expected_ids)

    actual_parents = {p.canonical_question_id for p in questions.parent_questions}
    actual_by_id = {u.canonical_question_id: u for u in mapping.mapped_units}
    actual_id_set = set(actual_by_id.keys())

    # Index baseline questions by number
    baseline_by_num: dict[str, dict[str, Any]] = {}
    if baseline_mapping:
        for bq in (baseline_mapping.get("extraction") or {}).get("questions") or []:
            baseline_by_num[str(bq.get("number") or "")] = bq

    rows: list[dict[str, Any]] = []
    substantive_expected = 0
    substantive_covered = 0
    substantive_correct = 0
    substantive_marked_unanswered = 0
    state_correct = 0

    for item in expected_units:
        qid = item["question_id"]
        exp_state = item["expected_answer_state"]
        exp_summary = item["expected_question_summary"]
        exp_keywords = [k.lower() for k in item.get("expected_answer_keywords") or []]

        # Baseline lookup (parent number if subquestion wasn't represented)
        base_q = baseline_by_num.get(qid)
        base_present = base_q is not None
        base_num = str(base_q.get("number")) if base_q else None
        base_ans = str(base_q.get("answer_text_raw") or "") if base_q else ""

        new_u = actual_by_id.get(qid)
        new_present = new_u is not None
        new_state = new_u.answer_state if new_u else "missing"
        new_ans = (
            (new_u.visual_transcription or new_u.answer_text_final or new_u.answer_text_raw)
            if new_u
            else ""
        )

        # Evaluate state classification & keyword evidence
        if new_state == exp_state or (exp_state == "answered" and new_state in {"answered", "partially_answered", "diagram_only"}):
            state_correct += 1

        remaining_issues: list[str] = []
        if not new_present:
            remaining_issues.append("Question unit missing from new mapping.")
        elif exp_state == "answered":
            substantive_expected += 1
            if new_state == "not_answered":
                substantive_marked_unanswered += 1
                remaining_issues.append("Substantive answer misclassified as not_answered.")
            elif new_u.answer_ids:
                substantive_covered += 1
                blob = (new_ans + " " + " ".join(new_u.answer_image_assets)).lower()
                if not exp_keywords or any(kw in blob for kw in exp_keywords):
                    substantive_correct += 1
                else:
                    remaining_issues.append(f"Expected evidence keywords {exp_keywords} not found in mapped text.")
        elif exp_state == "crossed_out":
            if new_state != "crossed_out":
                remaining_issues.append(f"Expected crossed_out state, got '{new_state}'.")
        elif exp_state == "not_answered":
            if new_state != "not_answered":
                remaining_issues.append(f"Expected not_answered state, got '{new_state}'.")

        rows.append(
            {
                "question_id": qid,
                "expected_question_summary": exp_summary,
                "baseline_question_present": base_present,
                "new_question_present": new_present,
                "baseline_question_number": base_num,
                "new_question_number": new_u.canonical_question_id if new_u else None,
                "expected_answer_state": exp_state,
                "actual_answer_state": new_state,
                "baseline_answer_text": base_ans,
                "new_answer_text": new_ans,
                "mapping_method": new_u.mapping_method if new_u else "missing",
                "visual_verification_used": new_u.visual_verification_used if new_u else False,
                "source_evidence": {
                    "question_pages": new_u.question_page_numbers if new_u else [],
                    "answer_pages": new_u.answer_page_numbers if new_u else [],
                    "question_images": new_u.question_image_assets if new_u else [],
                    "answer_images": new_u.answer_image_assets if new_u else [],
                },
                "validation_status": validation.validation_status,
                "remaining_issue": "; ".join(remaining_issues) if remaining_issues else None,
            }
        )

    tp_q = len(expected_id_set & actual_id_set)
    q_precision = round(tp_q / len(actual_id_set), 4) if actual_id_set else 0.0
    q_recall = round(tp_q / len(expected_id_set), 4) if expected_id_set else 0.0

    exp_subs = {qid for qid in expected_ids if "." in qid}
    act_subs = {qid for qid in actual_id_set if "." in qid}
    tp_sub = len(exp_subs & act_subs)
    sub_precision = round(tp_sub / len(act_subs), 4) if act_subs else 0.0
    sub_recall = round(tp_sub / len(exp_subs), 4) if exp_subs else 0.0

    return {
        "summary_metrics": {
            "parent_question_recall": f"{len(expected_parents & actual_parents)}/{len(expected_parents)}",
            "assessable_question_recall": f"{tp_q}/{len(expected_id_set)}",
            "question_precision": q_precision,
            "question_recall": q_recall,
            "explicit_subquestion_coverage": f"{tp_sub}/{len(exp_subs)}",
            "subquestion_precision": sub_precision,
            "subquestion_recall": sub_recall,
            "substantive_attempted_answer_coverage": f"{substantive_covered}/{substantive_expected}",
            "correct_substantive_answer_associations": f"{substantive_correct}/{substantive_expected}",
            "substantive_answers_marked_unanswered": substantive_marked_unanswered,
            "answer_state_classification_accuracy": round(state_correct / max(len(expected_units), 1), 4),
            "lost_substantive_answer_blocks": validation.coverage_metrics.get("lost_answer_count", 0),
            "accidental_duplicate_question_ids": sum(1 for e in validation.errors if e.code == "DUPLICATE_QUESTION_ID"),
            "unintended_answer_reuse": sum(1 for e in validation.errors if e.code == "UNINTENDED_ANSWER_REUSE"),
            "question_inventory_modifications_during_mapping": sum(
                1 for e in validation.errors if e.code in {"QUESTION_INVENTORY_MUTATED", "IDENTIFIER_OR_TEXT_MODIFIED"}
            ),
            "verified_examination_max_marks": questions.computed_max_marks,
        },
        "baseline_summary": {
            "parent_questions_present": len(baseline_by_num),
            "assessable_units_present": sum(1 for r in rows if r["baseline_question_present"]),
            "strategy": (baseline_mapping or {}).get("meta", {}).get("strategy"),
            "matched": (baseline_mapping or {}).get("meta", {}).get("matched"),
        },
        "per_question_comparison": rows,
    }
