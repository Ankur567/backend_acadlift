#!/usr/bin/env python3
"""Benchmark AcadLift assessments against teacher-reviewed reference JSON.

Usage:
  PYTHONPATH=. python scripts/benchmark_eval.py tests/fixtures/class8_science_reference.json

Does not fabricate results. Without ground-truth fixtures, exits with instructions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def mae(pairs: list[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    return sum(abs(a - b) for a, b in pairs) / len(pairs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Teacher-reviewed reference JSON")
    parser.add_argument(
        "--prediction",
        type=Path,
        help="Model output report JSON (optional; otherwise only validates reference)",
    )
    args = parser.parse_args(argv)

    if not args.reference.is_file():
        print(
            "Reference fixture missing. Provide teacher-reviewed data with fields:\n"
            "  questions[].number, awarded_marks, max_marks, misconceptions[], mapping_ok\n"
            "See tests/fixtures/class8_science_reference.json (labeled SAMPLE).",
            file=sys.stderr,
        )
        return 2

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if reference.get("label") == "SAMPLE":
        print("NOTE: reference is a SAMPLE fixture, not real teacher-reviewed data.")

    if not args.prediction:
        print(json.dumps({"reference_questions": len(reference.get("questions") or [])}, indent=2))
        print("Pass --prediction report.json to compute agreement metrics.")
        return 0

    prediction = json.loads(args.prediction.read_text(encoding="utf-8"))
    ref_by = {str(q["number"]): q for q in reference.get("questions") or []}
    pred_by = {str(q.get("number")): q for q in prediction.get("questions") or []}

    mark_pairs: list[tuple[float, float]] = []
    status_agree = 0
    compared = 0
    for number, ref_q in ref_by.items():
        pred_q = pred_by.get(number)
        if not pred_q:
            continue
        compared += 1
        if ref_q.get("awarded_marks") is not None and pred_q.get("awarded_marks") is not None:
            mark_pairs.append((float(ref_q["awarded_marks"]), float(pred_q["awarded_marks"])))
        if ref_q.get("status") and ref_q.get("status") == pred_q.get("status"):
            status_agree += 1

    metrics = {
        "questions_compared": compared,
        "status_agreement": (status_agree / compared) if compared else None,
        "marks_mae": mae(mark_pairs),
        "review_required_pred": sum(
            1 for q in prediction.get("questions") or [] if q.get("needs_teacher_review")
        ),
    }
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
