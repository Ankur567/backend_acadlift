"""Unit tests for analysis Pydantic models and compatibility serialization."""

from __future__ import annotations

import json

from app.analysis.models import (
    EvaluatedQuestion,
    RequirementAssessment,
    evaluated_to_compat_question,
    validate_evaluation,
)


def test_requirement_assessment_coerces_llm_quirks() -> None:
    payload = {
        "number": "1",
        "question_text": "State the principle of moments.",
        "answer_text_raw": "Sum of clockwise moments = sum of anticlockwise moments",
        "status": "strong",
        "requirements": [
            {
                "requirement": "Equate clockwise and anticlockwise moments",
                "student_evidence": "Sum of clockwise moments = sum of anticlockwise moments",
                "assessment": "met",
                "expected_principle": None,
                "error_category": "",
                "source_page": "p1",
                "source_image": None,
                "uncertainty": None,
                "needs_teacher_review": None,
            },
            {
                "requirement": "Mention equilibrium condition",
                "student_evidence": None,
                "assessment": "not_met",
                "expected_principle": "In equilibrium",
                "error_category": "concept",
                "source_page": "none",
            },
        ],
    }

    question, _warnings = validate_evaluation(payload)
    assert all(isinstance(r, RequirementAssessment) for r in question.requirements)
    assert question.requirements[0].error_category is None
    assert question.requirements[0].source_page == 1
    assert question.requirements[0].expected_principle == ""
    assert question.requirements[1].error_category == "conceptual"
    assert question.requirements[1].source_page is None

    compat = evaluated_to_compat_question(question)
    assert len(compat["requirements"]) == 2
    json.dumps(compat)


def test_evaluated_to_compat_question_handles_dict_requirements() -> None:
    question = EvaluatedQuestion.model_construct(
        number="1",
        requirements=[{"requirement": "Fallback dict item", "assessment": "met"}],
        source_regions=[{"page": 1, "note": "raw dict"}],
        calculation_errors=[{"category": "arithmetic", "description": "2+2=5"}],
    )
    compat = evaluated_to_compat_question(question)
    assert compat["requirements"] == [
        {"requirement": "Fallback dict item", "assessment": "met"}
    ]
    assert compat["source_regions"] == [{"page": 1, "note": "raw dict"}]
    json.dumps(compat)
