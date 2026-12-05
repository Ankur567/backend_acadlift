"""Unit & integration tests for Stages A1, A2, A3, A4, recovery, and Stage B/C gating."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.analysis.answer_extractor import extract_answer_inventory
from app.analysis.mapper import map_answers_to_questions
from app.analysis.mmd_parser import reconstruct_document
from app.analysis.models import EvaluatedQuestion, validate_profile
from app.analysis.pipeline_v4 import run_v4_stages_a
from app.analysis.question_extractor import extract_question_inventory
from app.analysis.recovery import RecoveryConfig, run_bounded_recovery
from app.analysis.schemas_v4 import (
    AnswerBlock,
    AnswerInventoryV4,
    QuestionInventoryV4,
    QuestionUnit,
)
from app.analysis.validator import validate_mapping
from app.analysis.visual_verifier import VerificationBudget, VisualVerifier


def test_parent_child_marks_not_double_counted() -> None:
    mmd = r"""
\begin{tabular}[t]{|l|l|l|}
\hline Class - X & Subject-Physics & F. M.- 5 \\
\hline
\end{tabular}

\begin{tabular}[t]{|l|l|l|}
\hline Q1 & Define force. & 2 \\
\hline Q2 & Answer the following:
\begin{itemize}
\item[a)] First part
\item[b)] Second part
\end{itemize} & 3 \\
\hline
\end{tabular}
"""
    doc = reconstruct_document(document_id="marks_test", document_type="question_paper", mmd_text=mmd)
    inv = extract_question_inventory(doc)
    assert len(inv.parent_questions) == 2
    assert len(inv.assessable_units) == 3  # 1, 2.a, 2.b
    assert inv.declared_max_marks == 5.0
    assert inv.computed_max_marks == 5.0
    by_id = {u.canonical_question_id: u for u in inv.assessable_units}
    assert by_id["1"].max_marks == 2.0
    assert by_id["2.a"].max_marks is None
    assert by_id["2.a"].parent_max_marks == 3.0
    assert by_id["2.a"].marks_allocation_status == "shared_parent"
    assert by_id["2.b"].max_marks is None
    assert by_id["2.b"].marks_allocation_status == "shared_parent"


def test_answer_continuation_and_conservation() -> None:
    q_inv = QuestionInventoryV4(
        document_id="q1",
        parent_questions=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_raw="Explain gravity.", question_text_verified="Explain gravity.", max_marks=2.0),
        ],
        assessable_units=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_raw="Explain gravity.", question_text_verified="Explain gravity.", max_marks=2.0),
        ],
    ).seal()
    a_inv = AnswerInventoryV4(
        document_id="a1",
        answers=[
            AnswerBlock(
                answer_id="ans_001",
                detected_question_label="Q1",
                normalized_question_label="1",
                answer_text_raw="Gravity pulls masses together.",
                answer_text_normalized="Gravity pulls masses together.",
                answer_text_final="Gravity pulls masses together.",
                answer_page_numbers=[1],
                identifier_confidence="high",
            ),
            AnswerBlock(
                answer_id="ans_002",
                detected_question_label="",
                normalized_question_label="",
                answer_text_raw="Its strength decreases with distance squared.",
                answer_text_normalized="Its strength decreases with distance squared.",
                answer_text_final="Its strength decreases with distance squared.",
                answer_page_numbers=[2],
                continuation_of="ans_001",
                identifier_confidence="medium",
            ),
        ],
    )
    mapping = map_answers_to_questions(q_inv, a_inv)
    assert mapping.merged_continuations == {"ans_002": "1"}
    assert mapping.mapped_units[0].answer_ids == ["ans_001", "ans_002"]
    assert mapping.mapped_units[0].answer_page_numbers == [1, 2]
    val = validate_mapping(q_inv, a_inv, mapping)
    assert val.evaluation_allowed is True
    assert val.coverage_metrics["answer_conservation_rate"] == 1.0


def test_validator_detects_duplicates_reuse_and_state_inconsistency() -> None:
    q_inv = QuestionInventoryV4(
        document_id="q_val",
        parent_questions=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_raw="Q1 text", question_text_verified="Q1 text", max_marks=2.0),
            QuestionUnit(question_id="q_2", original_question_label="Q2", canonical_question_id="2", question_text_raw="Q2 text", question_text_verified="Q2 text", max_marks=2.0),
        ],
        assessable_units=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_raw="Q1 text", question_text_verified="Q1 text", max_marks=2.0),
            QuestionUnit(question_id="q_2", original_question_label="Q2", canonical_question_id="2", question_text_raw="Q2 text", question_text_verified="Q2 text", max_marks=2.0),
        ],
    ).seal()
    a_inv = AnswerInventoryV4(
        document_id="a_val",
        answers=[
            AnswerBlock(
                answer_id="ans_001",
                normalized_question_label="1",
                answer_text_raw="Answer one",
                answer_text_normalized="Answer one",
                answer_text_final="Answer one",
                answer_page_numbers=[1],
            )
        ],
    )
    mapping = map_answers_to_questions(q_inv, a_inv)

    # Corrupt mapping: duplicate Q1, reuse ans_001 on Q2, and mark Q2 answered with empty text
    mapping.mapped_units.append(mapping.mapped_units[0].model_copy(deep=True))
    mapping.mapped_units[1].answer_ids = ["ans_001"]
    mapping.mapped_units[1].answer_state = "answered"
    mapping.mapped_units[1].answer_text_raw = ""
    mapping.mapped_units[1].answer_text_final = ""

    val = validate_mapping(q_inv, a_inv, mapping)
    codes = {e.code for e in val.errors}
    assert "DUPLICATE_QUESTION_ID" in codes
    assert "UNINTENDED_ANSWER_REUSE" in codes
    assert "ANSWERED_WITHOUT_EVIDENCE" in codes
    assert val.evaluation_allowed is False


def test_mapping_immutability_violation_detected() -> None:
    q_inv = QuestionInventoryV4(
        document_id="q_imm",
        parent_questions=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_raw="Original", question_text_verified="Original", max_marks=2.0),
        ],
        assessable_units=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_raw="Original", question_text_verified="Original", max_marks=2.0),
        ],
    ).seal()
    a_inv = AnswerInventoryV4(document_id="a_imm", answers=[])
    mapping = map_answers_to_questions(q_inv, a_inv)

    # Tamper with mapped question text after mapping
    mapping.mapped_units[0].question_text_raw = "Tampered question text!"
    val = validate_mapping(q_inv, a_inv, mapping)
    assert any(e.code == "IDENTIFIER_OR_TEXT_MODIFIED" for e in val.errors)
    assert val.evaluation_allowed is False

    # Tamper with sealed question inventory directly before mapping
    q_inv.assessable_units[0].question_text_raw = "Mutated directly"
    with pytest.raises(ValueError, match="hash mismatch"):
        map_answers_to_questions(q_inv, a_inv)


def test_stage_c_profile_never_confirms_weakness_from_unanswered_or_crossed_out() -> None:
    evaluated = [
        EvaluatedQuestion(number="2", question_text="Calorimetry Q", answer_state="not_answered", status="uncertain", topics=["Calorimetry"]),
        EvaluatedQuestion(number="5.a", question_text="DC motor Q", answer_state="crossed_out", status="uncertain", topics=["Electromagnetism"]),
        EvaluatedQuestion(number="7.a", question_text="Faraday Q", answer_text_raw="wrong law", answer_state="answered", status="weak", topics=["Electromagnetism"]),
    ]
    raw_profile = {
        "strength_topics": [],
        "weakness_topics": [
            {"topic": "Calorimetry", "why": "No answer provided", "question_numbers": ["2"]},
            {"topic": "Electromagnetism", "why": "Wrong Faraday's law", "question_numbers": ["7.a"]},
        ],
        "summary": "Summary",
    }
    profile, warnings = validate_profile(raw_profile, evaluated)
    assert [w.topic for w in profile.weakness_topics] == ["Electromagnetism"]
    assert any("Calorimetry" in w for w in warnings)
    assert any(u.get("topic") == "Calorimetry" for u in profile.uncertain_observations)


def test_recovery_terminates_cleanly_on_max_attempts_and_escalates() -> None:
    q_doc = reconstruct_document(document_id="q", document_type="question_paper", mmd_text="Q1. Explain.")
    a_doc = reconstruct_document(document_id="a", document_type="answer_script", mmd_text="")
    q_inv = QuestionInventoryV4(document_id="q", parent_questions=[], assessable_units=[]).seal()
    a_inv = AnswerInventoryV4(document_id="a", answers=[])
    mapping = map_answers_to_questions(q_inv, a_inv)
    val = validate_mapping(q_inv, a_inv, mapping)
    assert val.evaluation_allowed is False

    outcome = run_bounded_recovery(
        question_doc=q_doc,
        answer_doc=a_doc,
        question_inventory=q_inv,
        answer_inventory=a_inv,
        mapping=mapping,
        initial_validation=val,
        config=RecoveryConfig(max_attempts=2, deadline_seconds=30.0),
    )
    assert outcome.validation.validation_status == "manual_review_required"
    assert outcome.validation.evaluation_allowed is False
    assert any(a.status == "escalated" for a in outcome.validation.recovery_actions)
