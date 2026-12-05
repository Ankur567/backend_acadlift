"""AcadLift V4.1.1 Automated Integrity Tests.

Covers every required V4.1.1 failure mode without hardcoding exam-specific logic into production:
1. Scientifically incorrect reference keys (solenoid concentric circles, step-down transformer
   primary-thicker contradiction, diagram switch conflict).
2. Mathematical & calorimetry reference verification (Q2 30.93 g vs 24 g, Q8 50.71 g vs 100 g,
   truncated calculation strings, arithmetic step mismatches).
3. Reference cache poisoning prevention (unvalidated/conflicting references refused from cache;
   legacy unverified cache entries rejected on read; validated sets cached cleanly).
4. Official teacher score extraction & anti-full-marks-confusion guard (20/20 rejected when
   unanswered/crossed-out exist -> returns None; valid 6/20 verified cleanly).
5. Explicit graphical MCQ option extraction (written label, drawn option match, ambiguous never forced).
6. Unresolved handwriting/margin-fragment corrections (never marked reconciled when truncated
   margin conflict remains; high-res triggers fire reliably for Q4 & Q6.b patterns).
7. Reference-driven false misconception prevention (disputed/review_required reference blocks
   Stage B from emitting confirmed student misconceptions or calling Stage B LLM).
8. Stage C1 deterministic recommendation question-ID grounding (rec_01 obs_001 -> 1.i, repairing
   hallucinated 7.a).
9. Curriculum taxonomy separation (1.ii vs 4, 6.a vs 1.iii, 5.b vs 5.a, 8 vs 2).
"""

from __future__ import annotations

import json
from pathlib import Path

from app.analysis.correction_reconciler import (
    detect_high_res_triggers,
    extract_graphical_mcq_selections,
    reconcile_answer_evidence,
    verify_teacher_marks,
)
from app.analysis.curriculum_classifier import classify_question_unit
from app.analysis.evaluator_v4_1 import evaluate_all_units_v4_1, validate_evaluations_b1
from app.analysis.learning_intelligence import validate_learning_profile_c1
from app.analysis.reference_generator import (
    generate_reference_solutions,
    persist_validated_reference_cache,
)
from app.analysis.reference_validator import (
    solve_generic_calorimetry,
    validate_reference_solutions_b0_1,
    verify_arithmetic_steps_in_calculation,
)
from app.analysis.schemas_v4 import (
    AnswerCorrection,
    MappedQuestionUnit,
    MCQOption,
    QuestionInventoryV4,
    QuestionUnit,
)
from app.analysis.schemas_v4_1 import (
    ActionableRecommendation,
    AnswerEvidenceRecord,
    CurriculumClassification,
    EvidenceClaim,
    EvidenceConstrainedEvaluation,
    LearningProfileV41,
    MultidimensionalValidationReport,
    QuestionValidationOutcome,
    ReferenceSolutionV41,
    RubricRequirement,
    StructuredLearningObservation,
)


def test_b0_1_generic_calorimetry_catches_and_repairs_q2_and_q8_math_errors() -> None:
    """Generic calorimetry solver computes ~30.93 g (ice fusion) and ~50.71 g (calorimeter mixture)."""
    q2 = QuestionUnit(
        question_id="q_2",
        original_question_label="2",
        canonical_question_id="2",
        question_type="numerical",
        question_text_verified=(
            "How many grams of ice at -14°C are needed to cool 200 g of water from 25°C to 10°C? "
            "Take, specific heat capacity of ice = 0.5 cal g^-1 °C^-1 and latent heat of ice = 80 cal g^-1."
        ),
        max_marks=3.0,
        marks_allocation_status="explicit",
    )
    q8 = QuestionUnit(
        question_id="q_8",
        original_question_label="8",
        canonical_question_id="8",
        question_type="numerical",
        question_text_verified=(
            "A calorimeter of mass 50 g and specific heat capacity 0.42 J g^-1 °C^-1 contains some mass of water at 20°C. "
            "A metal piece of mass 20 g at 100°C is dropped into the calorimeter. After stirring, the final temperature of "
            "the mixture is found to be 22°C. Find the mass of water used in the calorimeter. "
            "[specific heat capacity of the metal piece = 0.3 J g^-1 °C^-1]"
        ),
        max_marks=3.0,
        marks_allocation_status="explicit",
    )

    c2 = solve_generic_calorimetry(q2.question_text_verified)
    assert c2 is not None
    assert abs(c2["computed_value"] - 30.93) < 0.05

    c8 = solve_generic_calorimetry(q8.question_text_verified)
    assert c8 is not None
    assert abs(c8["computed_value"] - 50.71) < 0.05

    q_inv = QuestionInventoryV4(
        document_id="cal_exam",
        subject_guess="Physics",
        class_level=10,
        parent_questions=[q2, q8],
        assessable_units=[q2, q8],
    ).seal()

    defective_refs = {
        "2": ReferenceSolutionV41(
            reference_solution_id="ref_2",
            question_id="2",
            expected_answer="24 g of ice",
            expected_calculation="m * 0.5 * 14 + m * 80 = 200 * 1 * 15 => m = 24 g",
            rubric_requirements=[RubricRequirement(requirement_id="req_2_1", description="Compute mass of ice.")],
        ),
        "8": ReferenceSolutionV41(
            reference_solution_id="ref_8",
            question_id="8",
            expected_answer="100 gm",
            expected_calculation="Heat lost by metal = 20 * 0.3 * ",
            rubric_requirements=[RubricRequirement(requirement_id="req_8_1", description="Compute mass of water.")],
        ),
    }

    validated, report = validate_reference_solutions_b0_1(
        question_inventory=q_inv,
        reference_solutions=defective_refs,
        classifications={},
    )
    assert report.repaired_count == 2
    assert report.cacheable is True
    assert "30.93" in validated["2"].expected_answer
    assert "50.71" in validated["8"].expected_answer
    assert validated["2"].verification_state == "validated_provisional"
    assert validated["8"].verification_state == "validated_provisional"
    assert any(i.rule_code == "DETERMINISTIC_NUMERICAL_MISMATCH" for i in report.issues)


def test_b0_1_catches_arithmetic_step_mismatch_and_truncated_expression() -> None:
    """AST arithmetic verifier flags mismatched LHS = RHS and trailing truncated operators."""
    bad_arith = verify_arithmetic_steps_in_calculation("Q = 20 * 0.3 * 78 = 500", "500 J")
    assert any(not f["ok"] and f["check"] == "step_arithmetic" for f in bad_arith)

    trunc = verify_arithmetic_steps_in_calculation("Heat lost = 20 * 0.3 * ", "100 gm")
    assert any(not f["ok"] and f["check"] == "truncated_calculation" for f in trunc)


def test_b0_1_catches_solenoid_concentric_circles_and_transformer_thickness_contradictions() -> None:
    """Scientific self-consistency catches solenoid concentric-circles error and step-down primary-thicker error."""
    q1ii = QuestionUnit(
        question_id="q_1.ii",
        original_question_label="ii",
        canonical_question_id="1.ii",
        question_type="mcq",
        question_text_verified="Which diagram represents the pattern of the magnetic field produced inside a current-carrying solenoid?",
        options=[
            MCQOption(option_id="a", label="a", text_verified="parallel straight lines"),
            MCQOption(option_id="b", label="b", text_verified="concentric circles"),
        ],
    )
    q6a = QuestionUnit(
        question_id="q_6.a",
        original_question_label="a",
        canonical_question_id="6.a",
        parent_question_id="6",
        shared_context="Given below is the diagram of a transformer.",
        question_type="diagram_based",
        question_text_verified="Identify the type of transformer with logic.",
    )
    q6b = QuestionUnit(
        question_id="q_6.b",
        original_question_label="b",
        canonical_question_id="6.b",
        parent_question_id="6",
        shared_context="Given below is the diagram of a transformer.",
        question_type="short_answer",
        question_text_verified="Which coil is made of thicker wire and why?",
    )

    q_inv = QuestionInventoryV4(
        document_id="em_exam",
        subject_guess="Physics",
        class_level=10,
        parent_questions=[q1ii, q6a],
        assessable_units=[q1ii, q6a, q6b],
    ).seal()

    refs = {
        "1.ii": ReferenceSolutionV41(
            reference_solution_id="ref_1.ii",
            question_id="1.ii",
            expected_answer="Option (a) because magnetic field lines inside a solenoid are concentric circles.",
            correct_option_id="a",
            rubric_requirements=[RubricRequirement(requirement_id="req_1.ii_1", description="Select option (a).")],
        ),
        "6.a": ReferenceSolutionV41(
            reference_solution_id="ref_6.a",
            question_id="6.a",
            expected_answer="Step-down transformer because primary coil has more turns than secondary coil.",
            rubric_requirements=[RubricRequirement(requirement_id="req_6.a_1", description="Identify step-down transformer.")],
        ),
        "6.b": ReferenceSolutionV41(
            reference_solution_id="ref_6.b",
            question_id="6.b",
            expected_answer="The primary coil is made of thicker wire because it carries higher current at lower voltage.",
            rubric_requirements=[RubricRequirement(requirement_id="req_6.b_1", description="Identify thicker coil.")],
        ),
    }

    validated, report = validate_reference_solutions_b0_1(
        question_inventory=q_inv,
        reference_solutions=refs,
        classifications={},
    )
    codes = {i.rule_code for i in report.issues}
    assert "SCIENTIFIC_SOLENOID_CONTRADICTION" in codes
    assert "SCIENTIFIC_TRANSFORMER_CONTRADICTION" in codes
    assert "concentric circles" not in validated["1.ii"].expected_answer.lower()
    assert "uniform" in validated["1.ii"].expected_answer.lower()
    assert "secondary" in validated["6.b"].expected_answer.lower()


def test_b0_1_cache_poisoning_prevention_rejects_unvalidated_and_legacy_entries(tmp_path: Path) -> None:
    """Invalid/conflicting references cannot be cached; legacy unverified cache files are ignored on load."""
    u = QuestionUnit(
        question_id="q_4",
        original_question_label="4",
        canonical_question_id="4",
        question_type="diagram_based",
        question_text_verified="State whether switch S1 is open or closed based on the compass diagram.",
    )
    q_inv = QuestionInventoryV4(
        document_id="cache_test",
        subject_guess="Physics",
        class_level=10,
        parent_questions=[u],
        assessable_units=[u],
    ).seal()
    cls_map = {"4": classify_question_unit(u, subject_guess="Physics")}

    conflicting_ref = ReferenceSolutionV41(
        reference_solution_id="ref_4",
        question_id="4",
        expected_answer="Switch S1 is closed.",
        verification_state="conflicting",
        verification_version="b0_1_v4.1.1",
        cache_key="poison_key_1",
        rubric_requirements=[RubricRequirement(requirement_id="req_4_1", description="State switch state.")],
    )
    # 1. Refuses to persist conflicting reference!
    assert (
        persist_validated_reference_cache(
            solutions={"4": conflicting_ref},
            question_inventory_hash=q_inv.immutable_hash,
            taxonomy_version="icse_class10_physics_v1_1",
            cache_key="poison_key_1",
            cache_dir=tmp_path,
        )
        is False
    )
    assert not (tmp_path / "poison_key_1.json").exists()

    # 2. Legacy v4.1 cache file without verification_version="b0_1_v4.1.1" is rejected on read!
    called = 0

    def mock_b0(prompt: str, images: list, max_tokens: int, stage: str) -> dict:
        nonlocal called
        called += 1
        return {
            "text": json.dumps({
                "reference_solutions": [
                    {
                        "question_id": "4",
                        "expected_answer": "Switch S1 is open because compass needle shows no coil deflection.",
                        "rubric_requirements": [{"requirement_id": "req_4_1", "description": "Identify open switch."}],
                    }
                ]
            }),
            "usage": {"inputTokens": 50, "outputTokens": 40, "totalTokens": 90},
        }

    # First run computes exact cache_key
    sols_fresh = generate_reference_solutions(
        question_inventory=q_inv,
        classifications=cls_map,
        invoke_fn=mock_b0,
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert called == 1
    ck = sols_fresh["4"].cache_key

    # Write a legacy unverified cache file under that exact cache_key
    (tmp_path / f"{ck}.json").write_text(
        json.dumps({"cache_key": ck, "solutions": {"4": sols_fresh["4"].model_dump()}}),
        encoding="utf-8",
    )

    # Next load MUST ignore the legacy unverified cache and regenerate!
    sols_reload = generate_reference_solutions(
        question_inventory=q_inv,
        classifications=cls_map,
        invoke_fn=mock_b0,
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert called == 2
    assert sols_reload["4"].cached_hit is False


def test_teacher_marks_verification_rejects_full_marks_confusion_and_accepts_verified_score(tmp_path: Path) -> None:
    """20/20 from printed 'Full Marks: 20' is rejected when unanswered units exist; verified 6/20 is accepted."""
    # Case 1: 20/20 raw teacher reference with 4 unanswered/crossed-out units -> REJECTED!
    rec_bad = verify_teacher_marks(
        declared_max_marks=20.0,
        raw_teacher_ref={"raw": "20/20"},
        answer_page_renders={},
        crops_dir=tmp_path,
        unanswered_or_crossed_count=4,
    )
    assert rec_bad.obtained_marks is None
    assert rec_bad.obtained_marks_verified is False
    assert rec_bad.verification_state == "rejected_full_marks_confusion"
    assert rec_bad.declared_max_marks == 20.0

    # Case 2: High-res header audit independently verifies 6/20 -> ACCEPTED!
    rec_good = verify_teacher_marks(
        declared_max_marks=20.0,
        raw_teacher_ref={"raw": "20/20"},
        answer_page_renders={},
        crops_dir=tmp_path,
        unanswered_or_crossed_count=4,
        header_override={
            "printed_full_marks": 20,
            "examiner_obtained_marks": 6,
            "raw_marks_text": "6/20",
            "verified": True,
            "evidence_description": "Handwritten red pen 6/20 in header marks box.",
        },
    )
    assert rec_good.obtained_marks == 6.0
    assert rec_good.obtained_marks_verified is True
    assert rec_good.verification_state == "verified"

    # Case 3: No legible teacher score -> returns None cleanly (never fabricates!)
    rec_none = verify_teacher_marks(
        declared_max_marks=20.0,
        raw_teacher_ref=None,
        answer_page_renders={},
        crops_dir=tmp_path,
        unanswered_or_crossed_count=0,
        header_override={"printed_full_marks": 20, "examiner_obtained_marks": None, "verified": False},
    )
    assert rec_none.obtained_marks is None
    assert rec_none.verification_state == "unavailable"


def test_graphical_mcq_extraction_and_ambiguous_refusal() -> None:
    """Graphical MCQ extractor resolves verified drawn/written option cleanly and refuses ambiguous ones."""
    u_ok = MappedQuestionUnit(
        question_id="q_1.ii",
        canonical_question_id="1.ii",
        original_question_label="ii",
        question_type="mcq",
        question_text_verified="Which diagram represents field inside a solenoid?",
        options=[
            MCQOption(option_id="a", label="a", text_verified="parallel straight lines", image_assets=["fig_a.jpg"]),
            MCQOption(option_id="b", label="b", text_verified="concentric circles", image_assets=["fig_b.jpg"]),
        ],
        answer_ids=["ans_1ii"],
        answer_state="answered",
        answer_image_assets=["ans_draw.jpg"],
    )
    ev_ok = AnswerEvidenceRecord(
        question_id="1.ii",
        answer_ids=["ans_1ii"],
        answer_state="answered",
        answer_text_ocr_raw="(a)",
        final_active_response="Student drew parallel straight lines with arrows.",
        verification_state="verified",
    ).seal()

    recs = extract_graphical_mcq_selections(
        mapped_units=[u_ok],
        evidence_by_qid={"1.ii": ev_ok},
        mcq_overrides={
            "1.ii": {
                "selected_option_id": "a",
                "has_written_label": True,
                "has_drawn_option": True,
                "candidate_options": ["a"],
                "evidence_summary": "Written (a) and drawn parallel field lines.",
                "uncertainty_reason": "",
            }
        },
    )
    assert recs["1.ii"].selected_option_id == "a"
    assert recs["1.ii"].extraction_method == "ocr_and_visual_combined"

    # Ambiguous graphical MCQ must NOT force a guess!
    recs_amb = extract_graphical_mcq_selections(
        mapped_units=[u_ok],
        evidence_by_qid={"1.ii": ev_ok},
        mcq_overrides={
            "1.ii": {
                "selected_option_id": "a",
                "has_written_label": False,
                "has_drawn_option": False,
                "candidate_options": ["a", "b"],
                "uncertainty_reason": "Two conflicting marks observed.",
            }
        },
    )
    assert recs_amb["1.ii"].selected_option_id is None
    assert recs_amb["1.ii"].extraction_method == "ambiguous_or_insufficient"


def test_unresolved_margin_fragment_never_reconciled_and_triggers_fire() -> None:
    """Truncated margin fragment (e.g. 'mary'/'condary') triggers high-res and prevents 'reconciled' status."""
    u = MappedQuestionUnit(
        question_id="q_6.b",
        canonical_question_id="6.b",
        original_question_label="b",
        question_type="short_answer",
        question_text_verified="Which coil is made of thicker wire and why?",
        answer_ids=["ans_6b"],
        answer_state="answered",
        answer_text_raw="mary The secondary coil is thicker",
        answer_text_normalized="mary The secondary coil is thicker",
        visual_transcription="The secondary coil is thicker",
        corrections=[
            AnswerCorrection(original_text="mary", corrected_text="", correction_type="crossed_out")
        ],
    )
    triggers = detect_high_res_triggers(u)
    assert len(triggers) >= 1

    ev, _ = reconcile_answer_evidence(
        u,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="not_applicable",
        teacher_isolation_note="",
    )
    assert ev.requires_manual_review is True
    assert ev.verification_state in {"ambiguous", "manual_review_required"}
    assert all(c.reconciliation_status != "reconciled" for c in ev.correction_events)


def test_disputed_reference_blocks_false_student_misconception() -> None:
    """A conflicting/review_required reference MUST block Stage B LLM calls and emit ZERO misconceptions."""
    u = MappedQuestionUnit(
        question_id="q_4",
        canonical_question_id="4",
        original_question_label="4",
        question_type="diagram_based",
        question_text_verified="State whether switch S1 is open or closed.",
        answer_ids=["ans_4"],
        answer_state="answered",
        answer_page_numbers=[2],
    )
    ev = AnswerEvidenceRecord(
        question_id="4",
        answer_ids=["ans_4"],
        answer_state="answered",
        final_active_response="The switch S1 is open as the compass points along the earth's magnetic field.",
        verification_state="verified",
    ).seal()
    disputed_ref = ReferenceSolutionV41(
        reference_solution_id="ref_4",
        question_id="4",
        expected_answer="Switch S1 is closed.",
        authority_status="disputed",
        verification_state="conflicting",
        verification_issues=["Independent diagram audit disagreed with batch reference."],
        rubric_requirements=[RubricRequirement(requirement_id="req_4_1", description="State switch state.")],
    )
    md = MultidimensionalValidationReport(
        question_outcomes={"4": QuestionValidationOutcome(question_id="4", readiness="ready")}
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Stage B LLM must NEVER be called when reference verification failed!")

    evals = evaluate_all_units_v4_1(
        mapped_units=[u],
        evidence_by_qid={"4": ev},
        multidim_validation=md,
        classifications={"4": CurriculumClassification(question_id="4", chapter="Electromagnetism", subtopic="Compass & switch")},
        reference_solutions={"4": disputed_ref},
        invoke_fn=fail_if_called,
    )
    assert len(evals) == 1
    assert evals[0].outcome_category == "requires_review"
    assert evals[0].marks_state == "evaluation_blocked"
    assert evals[0].claims == []

    # Even if an adversarial raw evaluation bypassed Stage B and emitted a misconception, Stage B1 strips it!
    bad_raw = EvidenceConstrainedEvaluation(
        question_id="4",
        reference_solution_id="ref_4",
        answer_evidence_hash=ev.answer_evidence_hash,
        student_answer_state="answered",
        student_final_response=ev.final_active_response,
        outcome_category="incorrect",
        legacy_status="weak",
        claims=[
            EvidenceClaim(
                claim_id="c_bad",
                claim_type="misconception",
                statement="Student wrongly thinks switch is open.",
                evidence_refs=["q:4"],
            )
        ],
    )
    repaired, b1_rep = validate_evaluations_b1(
        evaluations=[bad_raw],
        mapped_units=[u],
        evidence_by_qid={"4": ev},
        reference_solutions={"4": disputed_ref},
    )
    assert repaired[0].outcome_category == "requires_review"
    assert repaired[0].claims == []
    assert any(i.rule_code == "UNVALIDATED_REFERENCE_BLOCKED" for i in b1_rep.issues)


def test_stage_c1_repairs_recommendation_question_id_mismatch() -> None:
    """Stage C1 catches & repairs rec_01 hallucinating Q7.a when linked to obs_001 (Q1.i)."""
    u1 = MappedQuestionUnit(question_id="q_1.i", canonical_question_id="1.i", original_question_label="i", question_type="mcq")
    u7 = MappedQuestionUnit(question_id="q_7.a", canonical_question_id="7.a", original_question_label="a", question_type="short_answer")
    e1 = EvidenceConstrainedEvaluation(
        question_id="1.i",
        reference_solution_id="r1",
        outcome_category="incorrect",
        legacy_status="weak",
        validation_passed=True,
    )
    e7 = EvidenceConstrainedEvaluation(
        question_id="7.a",
        reference_solution_id="r7",
        outcome_category="incorrect",
        legacy_status="weak",
        validation_passed=True,
    )
    obs1 = StructuredLearningObservation(
        observation_id="obs_001",
        curriculum_topic_id="icse.10.phy.em.mag_field.parallel_conductors",
        chapter="Electromagnetism",
        topic="Magnetic effect of current",
        subtopic="Magnetic field of straight & parallel conductors",
        learning_objective="Apply right-hand thumb rule to parallel conductors.",
        observation_type="specific_learning_gap",
        description="Selected incorrect option on parallel conductors.",
        evidence_refs=["q:1.i:mcq_selection:d"],
        supporting_question_ids=["1.i"],
        evidence_sufficiency="limited",
        inference_strength="possible_inference",
        validation_status="validated",
    )
    bad_rec = ActionableRecommendation(
        recommendation_id="rec_01",
        related_observation_ids=["obs_001"],
        learning_objective="Apply right-hand thumb rule.",
        subtopic="Magnetic field of straight & parallel conductors",
        priority="high",
        what_to_learn="Review right-hand thumb rule",
        why_it_matters="Selected wrong field direction.",
        recommended_activity="Practice two parallel wires.",
        expected_learning_outcome="Determine resultant field at midpoint.",
        suggested_practice_type="conceptual_review",
        supporting_question_ids=["7.a"],  # HALLUCINATED MISMATCH!
    )
    profile = LearningProfileV41(observations=[obs1], recommendations=[bad_rec])
    repaired, c1_rep = validate_learning_profile_c1(
        profile=profile,
        evaluations=[e1, e7],
        mapped_units=[u1, u7],
        multidim_validation=MultidimensionalValidationReport(),
    )
    assert repaired.recommendations[0].supporting_question_ids == ["1.i"]
    assert any(i.rule_code == "RECOMMENDATION_QID_OBSERVATION_MISMATCH" for i in c1_rep.issues)


def test_taxonomy_separates_previously_colliding_physics_objectives() -> None:
    """Q1(ii) != Q4, Q6(a) != Q1(iii), Q5(b) != Q5(a), and Q8 != Q2 in curriculum taxonomy."""
    q1ii = QuestionUnit(
        question_id="q_1.ii",
        original_question_label="ii",
        canonical_question_id="1.ii",
        question_type="mcq",
        question_text_verified="Which of the following diagrams correctly represents the pattern of the magnetic field produced inside a current - carrying solenoid?",
    )
    q4 = QuestionUnit(
        question_id="q_4",
        original_question_label="4",
        canonical_question_id="4",
        question_type="diagram_based",
        question_text_verified="State whether the switch S1 is open or closed when a magnetic compass needle is placed near the coil.",
    )
    q1iii = QuestionUnit(
        question_id="q_1.iii",
        original_question_label="iii",
        canonical_question_id="1.iii",
        question_type="mcq",
        question_text_verified="Which of the following devices works on the principle of electromagnetic induction?",
        options=[MCQOption(option_id="b", label="b", text_verified="A.C. generator")],
    )
    q6a = QuestionUnit(
        question_id="q_6.a",
        original_question_label="a",
        canonical_question_id="6.a",
        shared_context="Given below is the diagram of a transformer :",
        question_type="diagram_based",
        question_text_verified="Identify the type of transformer with logic.",
    )
    q5a = QuestionUnit(
        question_id="q_5.a",
        original_question_label="a",
        canonical_question_id="5.a",
        shared_context="A d.c. motor is rotating in a clockwise direction.",
        question_type="short_answer",
        question_text_verified="State the principle on which a d.c. motor works.",
    )
    q5b = QuestionUnit(
        question_id="q_5.b",
        original_question_label="b",
        canonical_question_id="5.b",
        shared_context="A d.c. motor is rotating in a clockwise direction.",
        question_type="short_answer",
        question_text_verified="Function of split rings.",
    )
    q2 = QuestionUnit(
        question_id="q_2",
        original_question_label="2",
        canonical_question_id="2",
        question_type="numerical",
        question_text_verified="How many grams of ice at -14°C are needed to cool 200 g of water from 25°C to 10°C? Latent heat of ice = 80 cal/g.",
    )
    q8 = QuestionUnit(
        question_id="q_8",
        original_question_label="8",
        canonical_question_id="8",
        question_type="numerical",
        question_text_verified="A calorimeter of mass 50 g contains some mass of water at 20°C. A metal piece at 100°C is dropped into the calorimeter. Final temperature of the mixture is 22°C.",
    )

    c_1ii = classify_question_unit(q1ii, subject_guess="Physics")
    c_4 = classify_question_unit(q4, subject_guess="Physics")
    c_1iii = classify_question_unit(q1iii, subject_guess="Physics")
    c_6a = classify_question_unit(q6a, subject_guess="Physics")
    c_5a = classify_question_unit(q5a, subject_guess="Physics")
    c_5b = classify_question_unit(q5b, subject_guess="Physics")
    c_2 = classify_question_unit(q2, subject_guess="Physics")
    c_8 = classify_question_unit(q8, subject_guess="Physics")

    assert c_1ii.curriculum_topic_id == "icse.10.phy.em.mag_field.solenoid_field_pattern"
    assert c_4.curriculum_topic_id == "icse.10.phy.em.mag_field.compass_solenoid"
    assert c_1ii.curriculum_topic_id != c_4.curriculum_topic_id

    assert c_1iii.curriculum_topic_id == "icse.10.phy.em.induction.applications"
    assert c_6a.curriculum_topic_id == "icse.10.phy.em.transformer.identification"
    assert c_1iii.curriculum_topic_id != c_6a.curriculum_topic_id

    assert c_5a.curriculum_topic_id == "icse.10.phy.em.dc_motor.principle_and_parts"
    assert c_5b.curriculum_topic_id == "icse.10.phy.em.dc_motor.split_ring_commutator"
    assert c_5a.curriculum_topic_id != c_5b.curriculum_topic_id

    assert c_2.curriculum_topic_id == "icse.10.phy.heat.calorimetry.latent_heat_phase_change"
    assert c_8.curriculum_topic_id == "icse.10.phy.heat.calorimetry.method_of_mixtures_sensible"
    assert c_2.curriculum_topic_id != c_8.curriculum_topic_id
