"""Unit tests for deterministic math / unit substitution checks."""

from __future__ import annotations

from app.analysis.math_checks import (
    check_unit_substitution,
    findings_to_assessment_errors,
    merge_calculation_errors,
    normalize_math_text,
    scan_student_math,
)


def test_detects_converted_but_not_substituted_mof_line():
    text = """
    30 cm = 0.3 m
    MOF = 20x30 = 600 Nm
    """
    findings = check_unit_substitution(normalize_math_text(text))
    failures = [item for item in findings if not item.get("ok", True)]
    assert failures, "expected unit-substitution failure"
    assert failures[0]["category"] == "unit_conversion"
    assert "0.3" in failures[0]["expected"]
    assert "6" in failures[0]["expected"]


def test_scan_student_math_includes_substitution_and_ok_conversion():
    text = "30 cm = 0.3 m\nMOF = 20 × 30 = 600 Nm"
    findings = scan_student_math(text)
    kinds = {item.get("kind") for item in findings}
    assert "unit_conversion" in kinds
    assert "unit_substitution" in kinds or any(
        item.get("category") == "unit_conversion" and not item.get("ok", True)
        for item in findings
        if item.get("kind") == "unit_substitution"
    )
    errors = findings_to_assessment_errors(findings)
    assert any(
        "substituted" in (e.get("description") or "").lower()
        or "still used" in (e.get("description") or "").lower()
        for e in errors
    )


def test_no_false_positive_when_converted_value_used():
    text = "30 cm = 0.3 m\nMOF = 20 x 0.3 = 6 Nm"
    findings = check_unit_substitution(normalize_math_text(text))
    failures = [item for item in findings if not item.get("ok", True)]
    assert failures == []


def test_merge_calculation_errors_prefers_deterministic():
    det = [
        {
            "category": "unit_conversion",
            "description": "Deterministic: used 30 instead of 0.3",
            "evidence": "20x30 = 600 Nm",
            "expected": "20 x 0.3 = 6",
            "severity": "high",
            "intervention": "Substitute metres.",
            "source_ref": "deterministic_math",
        }
    ]
    llm = [
        {
            "category": "unit_conversion",
            "description": "Vague LLM note",
            "evidence": "20x30 = 600 Nm",
            "expected": "",
            "severity": "medium",
        },
        {
            "category": "arithmetic",
            "description": "Unrelated LLM finding",
            "evidence": "2+2=5",
            "expected": "4",
            "severity": "high",
        },
    ]
    merged = merge_calculation_errors(llm, det)
    assert len(merged) == 2
    assert merged[0]["description"].startswith("Deterministic")
    assert merged[1]["evidence"] == "2+2=5"


def test_merge_keeps_deterministic_when_llm_empty():
    det = [{"category": "arithmetic", "description": "bad product", "evidence": "2x3=7"}]
    assert merge_calculation_errors([], det) == det
    assert merge_calculation_errors(None, det) == det
