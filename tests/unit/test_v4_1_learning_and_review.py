"""Automated tests for Stage C / C1 Learning Intelligence Validation and
Authorized Teacher Review workflow (RBAC + audit history + recomputation).
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.analysis.learning_intelligence import (
    build_topic_learning_map,
    validate_learning_profile_c1,
)
from app.analysis.pipeline_v4_1 import apply_teacher_review_update
from app.analysis.schemas_v4 import MappedQuestionUnit
from app.analysis.schemas_v4_1 import (
    ActionableRecommendation,
    CurriculumClassification,
    EvidenceConstrainedEvaluation,
    FrontendAnalysisResponseV41,
    LearningProfileV41,
    MultidimensionalValidationReport,
    OutcomeDistributionCounts,
    QuestionOutcomeV41,
    StructuredLearningObservation,
    TeacherReviewRequest,
)
from app.core.auth import CognitoClaims
from app.core.authz import assert_teacher_reviewer


def test_stage_c1_enforces_all_learning_intelligence_integrity_rules() -> None:
    """Stage C1 catches unanswered weaknesses, MCQ mastery overclaims, invalid tax IDs, fake URLs, and provisional propagation."""
    units = [
        MappedQuestionUnit(question_id="q_1.iii", canonical_question_id="1.iii", original_question_label="iii", question_type="mcq"),
        MappedQuestionUnit(question_id="q_5.a", canonical_question_id="5.a", original_question_label="a", question_type="short_answer"),
        MappedQuestionUnit(question_id="q_4", canonical_question_id="4", original_question_label="4", question_type="short_answer"),
        MappedQuestionUnit(question_id="q_6.a", canonical_question_id="6.a", original_question_label="a", question_type="short_answer"),
        MappedQuestionUnit(question_id="q_6.b", canonical_question_id="6.b", original_question_label="b", question_type="short_answer"),
    ]
    evals = [
        EvidenceConstrainedEvaluation(question_id="1.iii", outcome_category="correct", legacy_status="strong", validation_passed=True),
        EvidenceConstrainedEvaluation(question_id="5.a", outcome_category="crossed_out", legacy_status="uncertain", validation_passed=True),
        EvidenceConstrainedEvaluation(question_id="4", outcome_category="requires_review", legacy_status="uncertain", needs_teacher_review=True, validation_passed=True),
        EvidenceConstrainedEvaluation(question_id="6.a", outcome_category="correct", legacy_status="strong", validation_passed=True),
        EvidenceConstrainedEvaluation(question_id="6.b", outcome_category="incorrect", legacy_status="weak", validation_passed=True),
    ]
    md = MultidimensionalValidationReport(evaluation_readiness="partially_ready", is_provisional=True)

    # Topic learning map must differentiate Electromagnetism subtopics (demonstrated vs needs practice vs unassessed)
    cls_map = {
        "6.a": CurriculumClassification(question_id="6.a", chapter="Electromagnetism", topic="Transformers", subtopic="Transformer identification", curriculum_topic_id="icse.10.phy.em.transformer.identification"),
        "6.b": CurriculumClassification(question_id="6.b", chapter="Electromagnetism", topic="Transformers", subtopic="Transformer winding thickness", curriculum_topic_id="icse.10.phy.em.transformer.winding_thickness"),
        "5.a": CurriculumClassification(question_id="5.a", chapter="Electromagnetism", topic="DC motor", subtopic="DC motor working principle", curriculum_topic_id="icse.10.phy.em.dc_motor.principle_and_parts"),
    }
    tmap = build_topic_learning_map(
        evaluations=[e for e in evals if e.question_id in cls_map],
        mapped_units=[u for u in units if u.canonical_question_id in cls_map],
        classifications=cls_map,
    )
    assert len(tmap) == 1 and tmap[0].chapter == "Electromagnetism"
    statuses = {s.subtopic: s.status for s in tmap[0].subtopics}
    assert statuses["Transformer identification"] == "demonstrated"
    assert statuses["Transformer winding thickness"] == "needs_practice"
    assert statuses["DC motor working principle"] == "not_assessed"

    # Deliberately flawed Stage C output to test all Stage C1 integrity repairs
    bad_profile = LearningProfileV41(
        is_provisional=False,  # WRONG: Q4 needs review!
        executive_summary="Student showed complete mastery of the chapter.",
        observations=[
            # 1. Single MCQ mastery overclaim
            StructuredLearningObservation(
                observation_id="o1",
                curriculum_topic_id="icse.10.phy.em.induction.applications",
                chapter="Electromagnetism",
                topic="Induction",
                subtopic="Induction applications",
                learning_objective="Identify AC generator",
                observation_type="demonstrated_understanding",
                description="Student achieved complete mastery of induction.",
                supporting_question_ids=["1.iii"],
                evidence_sufficiency="stronger_repeated",
            ),
            # 2. Crossed-out turned into confirmed weakness!
            StructuredLearningObservation(
                observation_id="o2",
                curriculum_topic_id="icse.10.phy.em.dc_motor.principle_and_parts",
                chapter="Electromagnetism",
                topic="DC motor",
                subtopic="DC motor principle",
                learning_objective="State DC motor principle",
                observation_type="evidence_supported_misconception",
                description="Confirmed DC motor weakness.",
                supporting_question_ids=["5.a"],
            ),
            # 3. Unresolved review question turned into confirmed gap + bogus taxonomy ID!
            StructuredLearningObservation(
                observation_id="o3",
                curriculum_topic_id="fake.bogus.id.999",
                chapter="Electromagnetism",
                topic="Compass",
                subtopic="Compass deflection",
                learning_objective="Explain compass deflection",
                observation_type="specific_learning_gap",
                description="Confirmed switch misconception.",
                supporting_question_ids=["4"],
            ),
            # 4. Non-existent question ref -> must be rejected!
            StructuredLearningObservation(
                observation_id="o4",
                curriculum_topic_id="icse.10.phy.em.transformer.identification",
                chapter="Electromagnetism",
                topic="Transformers",
                subtopic="Transformers",
                learning_objective="Identify transformer",
                observation_type="specific_learning_gap",
                description="Hallucinated Q99 error.",
                supporting_question_ids=["99"],
            ),
        ],
        recommendations=[
            ActionableRecommendation(
                recommendation_id="r1",
                related_observation_ids=["o2"],
                learning_objective="Check DC motor principle",
                subtopic="DC motor principle",
                priority="high",  # WRONG: unassessed must be 'diagnostic'!
                what_to_learn="Study DC motors",
                why_it_matters="Visit https://fake-tutor.example.com/dc-motor for notes.",  # FABRICATED URL!
                recommended_activity="Practice DC motors",
                expected_learning_outcome="Understand DC motor",
                supporting_question_ids=["5.a"],
            ),
            ActionableRecommendation(
                recommendation_id="r_orphan",
                related_observation_ids=["o4"],
                learning_objective="Orphan",
                what_to_learn="Orphan",
                why_it_matters="Orphan",
                recommended_activity="Orphan",
                expected_learning_outcome="Orphan",
                supporting_question_ids=["99"],
            ),
        ],
    )

    clean, val_report = validate_learning_profile_c1(
        profile=bad_profile,
        evaluations=evals,
        mapped_units=units,
        multidim_validation=md,
    )
    codes = {i.rule_code for i in val_report.issues}
    assert "INVALID_QUESTION_REFERENCE" in codes
    assert "MCQ_MASTERY_OVERCLAIM" in codes
    assert "UNANSWERED_BECAME_WEAKNESS" in codes
    assert "UNRESOLVED_TRANSCRIPTION_CONFIRMED_FINDING" in codes
    assert "INVALID_TAXONOMY_ID" in codes
    assert "FABRICATED_EXTERNAL_URL" in codes
    assert "UNASSESSED_RECOMMENDATION_NOT_DIAGNOSTIC" in codes
    assert "UNGROUNDED_RECOMMENDATION" in codes
    assert "PROVISIONAL_FLAG_PROPAGATED" in codes

    assert clean.is_provisional is True
    assert val_report.rejected_observations == 1
    obs_by_id = {o.observation_id: o for o in clean.observations}
    assert obs_by_id["o1"].evidence_sufficiency == "limited"
    assert obs_by_id["o2"].observation_type == "unassessed_learning_objective"
    assert obs_by_id["o3"].observation_type == "uncertain_finding_review_required"
    assert len(clean.recommendations) == 1
    assert clean.recommendations[0].priority == "diagnostic"
    assert "https://" not in clean.recommendations[0].why_it_matters


def test_teacher_review_rbac_and_audit_recomputation() -> None:
    """Students/parents are blocked with 403; authorized teacher updates evidence & reconciles counts."""
    student = CognitoClaims(sub="stu_1", email="student@school.edu", raw={"cognito:groups": ["student"]})
    parent = CognitoClaims(sub="par_1", email="parent@home.com", raw={"custom:role": "parent"})
    unprivileged = CognitoClaims(sub="usr_1", email="user@example.com", raw={})
    teacher = CognitoClaims(sub="tch_1", email="teacher@school.edu", raw={"cognito:groups": ["teacher"]})

    for bad_user in (student, parent, unprivileged):
        with pytest.raises(HTTPException) as exc:
            assert_teacher_reviewer(bad_user)
        assert exc.value.status_code == 403

    assert assert_teacher_reviewer(teacher) == "teacher"

    fe = FrontendAnalysisResponseV41(
        submission_id="sub_abc",
        exam_title="Physics Unit Test",
        processing_status="manual_review_required",
        evaluation_readiness="partially_ready",
        is_provisional=True,
        provisional_reasons=["Q4 requires confirmation."],
        counts=OutcomeDistributionCounts(
            total_assessable_units=1,
            parent_question_count=1,
            attempted_count=1,
            evaluated_count=0,
            requires_review=1,
        ),
        questions=[
            QuestionOutcomeV41(
                question_id="4",
                original_label="4",
                question_type="short_answer",
                question_text="State whether switch S1 is open or closed.",
                outcome_category="requires_review",
                answer_state="answered",
                verification_state="conflicting_evidence",
                evaluation_readiness="blocked_review_required",
                marks_state="evaluation_blocked",
                needs_teacher_review=True,
                review_reasons=["Ambiguous closed/opened"],
                student_final_response="Switch S1 is closed and opened.",
            )
        ],
    )
    report = {"workflow_version": "4.1", "v4_1": fe.model_dump(), "questions": [{"number": "4"}]}

    updated, audit = apply_teacher_review_update(
        report,
        submission_id="sub_abc",
        question_id="4",
        review_req=TeacherReviewRequest(
            action="correct_transcription",
            updated_response_text="Switch S1 is opened.",
            updated_outcome_category="incorrect",
            reason="Confirmed strikethrough through 'closed' on original script.",
        ),
        reviewer_sub=teacher.sub,
        reviewer_email=teacher.email,
        reviewer_role="teacher",
    )

    assert audit.reviewer_sub == "tch_1"
    assert audit.previous_value["student_final_response"] == "Switch S1 is closed and opened."
    assert audit.updated_value["student_final_response"] == "Switch S1 is opened."
    assert updated["v4_1"]["counts"]["requires_review"] == 0
    assert updated["v4_1"]["counts"]["incorrect"] == 1
    assert updated["v4_1"]["is_provisional"] is False
    assert len(updated["v4_1"]["review_audit_history"]) == 1
