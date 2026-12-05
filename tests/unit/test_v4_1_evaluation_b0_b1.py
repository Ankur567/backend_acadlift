"""Automated tests for V4.1 Curriculum Classification, Stage B0 Reference Caching,
Stage B Evidence-Constrained Evaluation, and Stage B1 Integrity Validation.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.analysis.curriculum_classifier import classify_question_unit
from app.analysis.evaluator_v4_1 import (
    evaluate_all_units_v4_1,
    validate_evaluations_b1,
)
from app.analysis.reference_generator import (
    generate_reference_solutions,
    persist_validated_reference_cache,
)
from app.analysis.reference_validator import validate_reference_solutions_b0_1
from app.analysis.schemas_v4 import (
    MCQOption,
    MappedQuestionUnit,
    QuestionInventoryV4,
    QuestionUnit,
)
from app.analysis.schemas_v4_1 import (
    AnswerEvidenceRecord,
    AssessmentDimensions,
    CurriculumClassification,
    EvidenceClaim,
    EvidenceConstrainedEvaluation,
    MultidimensionalValidationReport,
    QuestionValidationOutcome,
    ReferenceSolutionV41,
    RequirementAssessmentV41,
    RubricRequirement,
)


def test_curriculum_classifier_assigns_precise_subtopics_no_irrelevant_tags() -> None:
    """Q4 compass must classify to Electromagnetism (never Calorimetry/Refraction); unsupported subject -> provisional."""
    q_compass = QuestionUnit(
        question_id="q_4",
        original_question_label="4",
        canonical_question_id="4",
        question_type="short_answer",
        question_text_raw="State whether the switch S1 is open or closed when the magnetic compass needle deflects near the coil.",
        question_text_verified="State whether the switch S1 is open or closed when the magnetic compass needle deflects near the coil.",
    )
    cls = classify_question_unit(q_compass, subject_guess="Physics", board_hint="ICSE", class_level=10)
    assert cls.classification_status == "taxonomy_matched"
    assert cls.chapter == "Electromagnetism"
    assert "Calorimetry" not in cls.chapter and "Light" not in cls.chapter
    assert cls.curriculum_topic_id == "icse.10.phy.em.mag_field.compass_solenoid"

    # Unsupported subject emits explicit provisional_unmapped without inventing official IDs
    q_history = QuestionUnit(
        question_id="q_h1",
        original_question_label="1",
        canonical_question_id="1",
        question_text_raw="Explain the causes of the French Revolution.",
    )
    cls_h = classify_question_unit(q_history, subject_guess="History", board_hint="ICSE")
    assert cls_h.classification_status == "provisional_unmapped"
    assert cls_h.curriculum_topic_id.startswith("provisional.")


def test_b0_reference_solution_caching_reuses_without_student_leakage(tmp_path: Path) -> None:
    """Stage B0 caches question-only solutions across students; second call hits cache with 0 LLM calls."""
    u = QuestionUnit(
        question_id="q_1.i",
        original_question_label="i",
        canonical_question_id="1.i",
        question_type="mcq",
        question_text_raw="Two parallel wires carry equal current in the same direction. Magnetic field at midpoint is:",
        question_text_verified="Two parallel wires carry equal current in the same direction. Magnetic field at midpoint is:",
        options=[
            MCQOption(option_id="a", label="a", text_verified="vertically upward"),
            MCQOption(option_id="b", label="b", text_verified="along the wire"),
            MCQOption(option_id="c", label="c", text_verified="zero"),
            MCQOption(option_id="d", label="d", text_verified="vertically downward"),
        ],
        max_marks=1.0,
        marks_allocation_status="explicit",
    )
    q_inv = QuestionInventoryV4(
        document_id="exam_1",
        subject_guess="Physics",
        class_level=10,
        parent_questions=[u],
        assessable_units=[u],
    ).seal()
    cls_map = {"1.i": classify_question_unit(u, subject_guess="Physics")}

    call_count = 0

    def mock_b0(prompt: str, images: list, max_tokens: int, stage: str) -> dict:
        nonlocal call_count
        call_count += 1
        return {
            "text": json.dumps(
                {
                    "reference_solutions": [
                        {
                            "question_id": "1.i",
                            "expected_answer": "Option (c) zero, because opposite magnetic fields cancel at the midpoint.",
                            "correct_option_id": "c",
                            "required_concepts": ["Superposition of magnetic fields"],
                            "rubric_requirements": [
                                {
                                    "requirement_id": "req_1.i_1",
                                    "description": "Select option (c) zero.",
                                    "marks_weight": 1.0,
                                    "mandatory": True,
                                }
                            ],
                        }
                    ]
                }
            ),
            "usage": {"inputTokens": 100, "outputTokens": 60, "totalTokens": 160},
        }

    sols1 = generate_reference_solutions(
        question_inventory=q_inv,
        classifications=cls_map,
        invoke_fn=mock_b0,
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert call_count == 1
    assert sols1["1.i"].correct_option_id == "c"
    assert sols1["1.i"].authority_status == "ai_generated_provisional"
    assert sols1["1.i"].cached_hit is False

    # V4.1.1: Reference cache is persisted ONLY AFTER Stage B0.1 validation succeeds!
    val_sols1, val_report = validate_reference_solutions_b0_1(
        question_inventory=q_inv,
        reference_solutions=sols1,
        classifications=cls_map,
    )
    assert val_report.cacheable is True
    assert persist_validated_reference_cache(
        solutions=val_sols1,
        question_inventory_hash=q_inv.immutable_hash,
        taxonomy_version="icse_class10_physics_v1_1",
        cache_key=val_sols1["1.i"].cache_key,
        cache_dir=tmp_path,
    )

    # Second student on same exam hits validated cache with ZERO additional LLM calls!
    sols2 = generate_reference_solutions(
        question_inventory=q_inv,
        classifications=cls_map,
        invoke_fn=mock_b0,
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert call_count == 1
    assert sols2["1.i"].cached_hit is True
    assert sols2["1.i"].correct_option_id == "c"


def test_deterministic_mcq_q1i_incorrect_and_q1iv_no_calculation_working() -> None:
    """Q1(i) wrong MCQ gets ZERO positive concept claims; Q1(iv) right MCQ gets NO calculation-method claim."""
    u1 = MappedQuestionUnit(
        question_id="q_1.i",
        canonical_question_id="1.i",
        original_question_label="i",
        question_type="mcq",
        question_text_verified="Magnetic field at midpoint between two parallel wires:",
        options=[
            MCQOption(option_id="c", label="c", text_verified="zero"),
            MCQOption(option_id="d", label="d", text_verified="in the vertically downward direction"),
        ],
        max_marks=1.0,
        marks_allocation_status="explicit",
        answer_ids=["ans_1"],
        answer_state="answered",
        answer_page_numbers=[1],
    )
    u4 = MappedQuestionUnit(
        question_id="q_1.iv",
        canonical_question_id="1.iv",
        original_question_label="iv",
        question_type="mcq",
        question_text_verified="Calculate heat absorbed when mass 0.5 kg rises from 20 C to 70 C (c = 450 J/kgK):",
        options=[
            MCQOption(option_id="a", label="a", text_verified="11.25 kJ"),
            MCQOption(option_id="b", label="b", text_verified="22.5 kJ"),
        ],
        max_marks=1.0,
        marks_allocation_status="explicit",
        answer_ids=["ans_4"],
        answer_state="answered",
        answer_page_numbers=[1],
    )
    ev1 = AnswerEvidenceRecord(
        question_id="1.i",
        answer_ids=["ans_1"],
        answer_state="answered",
        final_active_response="d) in the vertically downward direction",
        verification_state="verified",
    ).seal()
    ev4 = AnswerEvidenceRecord(
        question_id="1.iv",
        answer_ids=["ans_4"],
        answer_state="answered",
        final_active_response="(a) 11.25 kJ",
        verification_state="verified",
    ).seal()
    refs = {
        "1.i": ReferenceSolutionV41(
            reference_solution_id="ref_1.i",
            question_id="1.i",
            expected_answer="Option (c) zero.",
            correct_option_id="c",
            verification_state="validated_provisional",
            rubric_requirements=[RubricRequirement(requirement_id="req_1.i_1", description="Select option (c)")],
        ),
        "1.iv": ReferenceSolutionV41(
            reference_solution_id="ref_1.iv",
            question_id="1.iv",
            expected_answer="Option (a) 11.25 kJ.",
            correct_option_id="a",
            verification_state="validated_provisional",
            rubric_requirements=[RubricRequirement(requirement_id="req_1.iv_1", description="Select option (a)")],
        ),
    }
    md = MultidimensionalValidationReport(
        question_outcomes={
            "1.i": QuestionValidationOutcome(question_id="1.i", readiness="ready"),
            "1.iv": QuestionValidationOutcome(question_id="1.iv", readiness="ready"),
        }
    )

    llm_called = False

    def fail_if_llm_called(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        raise AssertionError("Deterministic MCQs must NOT invoke LLM!")

    evals = evaluate_all_units_v4_1(
        mapped_units=[u1, u4],
        evidence_by_qid={"1.i": ev1, "1.iv": ev4},
        multidim_validation=md,
        classifications={
            "1.i": CurriculumClassification(question_id="1.i", chapter="Electromagnetism", subtopic="Parallel conductors"),
            "1.iv": CurriculumClassification(question_id="1.iv", chapter="Calorimetry", subtopic="Heat capacity Q = mcΔT"),
        },
        reference_solutions=refs,
        invoke_fn=fail_if_llm_called,
    )
    assert llm_called is False
    e1, e4 = evals[0], evals[1]

    # Q1(i) assertions
    assert e1.outcome_category == "incorrect"
    assert e1.mcq_selection_status == "incorrect_selection"
    assert not any(c.claim_type == "demonstrated_concept" for c in e1.claims)

    # Q1(iv) assertions: correct option selected, NO calculation method claimed!
    assert e4.outcome_category == "correct"
    assert e4.dimensions.calculation_correctness == "not_applicable"
    assert e4.dimensions.evidence_sufficiency == "limited"
    assert "no written calculation steps" in e4.why_explanation.lower()


def test_stage_b1_catches_cross_question_contamination_mutation_and_grammar_downgrade() -> None:
    """Stage B1 detects & repairs: mutated student text, Q7(b)->Q7(a) Lenz bleed, grammar downgrade on Q3, invalid marks, teacher leak."""
    u_7a = MappedQuestionUnit(
        question_id="q_7.a",
        canonical_question_id="7.a",
        original_question_label="a",
        question_type="short_answer",
        question_text_verified="State Faraday's laws of electromagnetic induction.",
        marks_allocation_status="shared_parent",
        answer_ids=["ans_7a"],
        answer_state="answered",
        answer_page_numbers=[3],
    )
    u_7b = MappedQuestionUnit(
        question_id="q_7.b",
        canonical_question_label="b",
        canonical_question_id="7.b",
        original_question_label="b",
        question_type="short_answer",
        question_text_verified="Explain how Lenz's law obeys conservation of energy.",
        marks_allocation_status="shared_parent",
        answer_ids=["ans_7b"],
        answer_state="answered",
        answer_page_numbers=[3],
    )
    u_3 = MappedQuestionUnit(
        question_id="q_3",
        canonical_question_id="3",
        original_question_label="3",
        question_type="short_answer",
        question_text_verified="Why is soft iron used for the core of an electromagnet?",
        max_marks=2.0,
        marks_allocation_status="explicit",
        answer_ids=["ans_3"],
        answer_state="answered",
        answer_page_numbers=[1],
    )

    ev_7a = AnswerEvidenceRecord(
        question_id="7.a",
        answer_ids=["ans_7a"],
        answer_state="answered",
        final_active_response="Faraday's laws state that the induced current travels at the direction of the electromagnet.",
        verification_state="verified",
    ).seal()
    ev_7b = AnswerEvidenceRecord(
        question_id="7.b",
        answer_ids=["ans_7b"],
        answer_state="answered",
        final_active_response="Lenz's law opposes the mechanical cause and converts energy.",
        verification_state="verified",
    ).seal()
    ev_3 = AnswerEvidenceRecord(
        question_id="3",
        answer_ids=["ans_3"],
        answer_state="answered",
        final_active_response="Soft iron loses magnetism quickly when current is switched off.",
        verification_state="verified",
    ).seal()

    refs = {
        "7.a": ReferenceSolutionV41(
            reference_solution_id="ref_7a",
            question_id="7.a",
            expected_answer="Changing magnetic flux induces EMF proportional to rate of change of flux.",
            verification_state="validated_provisional",
            rubric_requirements=[RubricRequirement(requirement_id="req_7a_1", description="State Faraday's two laws.")],
        ),
        "7.b": ReferenceSolutionV41(
            reference_solution_id="ref_7b",
            question_id="7.b",
            expected_answer="Mechanical work done against opposing magnetic force converts into electrical energy.",
            verification_state="validated_provisional",
            rubric_requirements=[RubricRequirement(requirement_id="req_7b_1", description="Link Lenz's law to conservation of energy.")],
        ),
        "3": ReferenceSolutionV41(
            reference_solution_id="ref_3",
            question_id="3",
            expected_answer="Soft iron has low retentivity and loses magnetism quickly when current stops.",
            verification_state="validated_provisional",
            rubric_requirements=[RubricRequirement(requirement_id="req_3_1", description="Explain low retentivity / easy demagnetization of soft iron.")],
        ),
    }

    # Adversarially defective raw Stage B outputs mimicking exact V4 bugs!
    raw_7a = EvidenceConstrainedEvaluation(
        question_id="7.a",
        reference_solution_id="ref_7a",
        answer_evidence_hash="tampered_hash",
        student_answer_state="answered",
        student_final_response="Faraday's laws... Lenz's law opposes the mechanical cause.",  # MUTATED + CONTAMINATED!
        outcome_category="partial",
        legacy_status="partial",
        provisional_marks_awarded=1.5,  # ILLEGAL on shared_parent!
        marks_allocation_status="shared_parent",
        requirement_assessments=[
            RequirementAssessmentV41(requirement_id="req_7a_1", assessment="not_met", student_evidence_quote="invented quote not written"),
            RequirementAssessmentV41(requirement_id="req_invented_lenz", assessment="met"),  # INVENTED REQUIREMENT!
        ],
        claims=[
            EvidenceClaim(
                claim_id="c1",
                claim_type="demonstrated_concept",
                statement="Student accurately explained how mechanical opposition converts energy in Lenz law.",  # CROSS-QUESTION CONTAMINATION!
                evidence_refs=["q:7.a"],
            ),
            EvidenceClaim(
                claim_id="c2",
                claim_type="learning_gap",
                statement="Teacher gave 0 marks in red ink.",  # TEACHER LEAK!
                evidence_refs=["q:7.a"],
            ),
        ],
        why_explanation="Teacher awarded 1/2 marks in red ink.",
    )
    raw_7b = EvidenceConstrainedEvaluation(
        question_id="7.b",
        reference_solution_id="ref_7b",
        answer_evidence_hash=ev_7b.answer_evidence_hash,
        student_answer_state="answered",
        student_final_response=ev_7b.final_active_response,
        outcome_category="partial",
        legacy_status="partial",
        requirement_assessments=[RequirementAssessmentV41(requirement_id="req_7b_1", assessment="partially_met")],
        claims=[EvidenceClaim(claim_id="c7b", claim_type="learning_gap", statement="Incomplete energy conservation link.", evidence_refs=["q:7.b"])],
    )
    # Q3: ALL mandatory requirements met, zero conceptual errors, yet wrongly downgraded to 'partial' for grammar!
    raw_3 = EvidenceConstrainedEvaluation(
        question_id="3",
        reference_solution_id="ref_3",
        answer_evidence_hash=ev_3.answer_evidence_hash,
        student_answer_state="answered",
        student_final_response=ev_3.final_active_response,
        outcome_category="partial",  # FALSE DOWNGRADE!
        legacy_status="partial",
        provisional_marks_awarded=5.0,  # EXCEEDS MAX MARKS 2.0!
        maximum_marks=2.0,
        marks_allocation_status="explicit",
        requirement_assessments=[RequirementAssessmentV41(requirement_id="req_3_1", assessment="met", student_evidence_quote="Soft iron loses magnetism quickly")],
        claims=[
            EvidenceClaim(claim_id="c3_ok", claim_type="demonstrated_concept", statement="Correctly explained easy demagnetization.", evidence_refs=["q:3"]),
            EvidenceClaim(claim_id="c3_pres", claim_type="presentation_note", statement="Could use more formal phrasing.", evidence_refs=["q:3"]),
        ],
    )

    repaired, report = validate_evaluations_b1(
        evaluations=[raw_7a, raw_7b, raw_3],
        mapped_units=[u_7a, u_7b, u_3],
        evidence_by_qid={"7.a": ev_7a, "7.b": ev_7b, "3": ev_3},
        reference_solutions=refs,
    )
    codes = {i.rule_code for i in report.issues}
    assert "IMMUTABLE_EVIDENCE_MUTATED" in codes
    assert "INVENTED_EXTRA_REQUIREMENT" in codes
    assert "INVENTED_STUDENT_STATEMENT" in codes
    assert "CROSS_QUESTION_CONTAMINATION" in codes
    assert "TEACHER_ANNOTATION_LEAKAGE" in codes
    assert "REQUIREMENT_STATUS_INCONSISTENCY" in codes
    assert "INVALID_AWARDED_MARKS" in codes

    rep_by_q = {e.question_id: e for e in repaired}
    # Q7(a) restored to immutable student text, contaminated claim & invented req removed, outcome = incorrect!
    assert rep_by_q["7.a"].student_final_response == ev_7a.final_active_response
    assert rep_by_q["7.a"].provisional_marks_awarded is None
    assert len(rep_by_q["7.a"].requirement_assessments) == 1
    assert rep_by_q["7.a"].outcome_category == "incorrect"
    # Q3 upgraded back to 'correct' & marks clamped <= 2.0!
    assert rep_by_q["3"].outcome_category == "correct"
    assert rep_by_q["3"].provisional_marks_awarded == 2.0
