"""Run AcadLift V4 pipeline against a regression fixture and emit full audit artifacts.

Never overwrites the original fixture directory. Writes all structured JSON audit
artifacts into artifacts/acadlift_mapping_audit/ (or --out-dir).

Usage:
    PYTHONPATH=backend ./backend/acadvenv/bin/python backend/scripts/run_v4_audit.py
    PYTHONPATH=backend ./backend/acadvenv/bin/python backend/scripts/run_v4_audit.py --offline
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from app.analysis.bedrock import get_profile, resolve_model_key, runtime_client, session as bedrock_session
from app.analysis.metrics import score_against_ground_truth
from app.analysis.models import EvaluatedQuestion, evaluated_to_compat_question
from app.analysis.pipeline_v4 import mapped_unit_to_stage_b_package, run_v4_stages_a
from app.analysis.runner import (
    load_pack,
    load_syllabus,
    map_images,
    render_pdf_pages,
    rewrite_mmd_image_refs,
    stage_b_evaluate_question,
    stage_c_profile,
)
from app.analysis.visual_verifier import VerificationBudget, VisualVerifier
from app.core.config import BACKEND_ROOT, DEFAULT_SYLLABUS, aws_profile, aws_region

REPO_ROOT = BACKEND_ROOT.parent
DEFAULT_FIXTURE = BACKEND_ROOT / "output" / "Physics_test_68ddff8a"
DEFAULT_GT = BACKEND_ROOT / "tests" / "fixtures" / "physics_exam_ground_truth.json"
DEFAULT_AUDIT_DIR = REPO_ROOT / "artifacts" / "acadlift_mapping_audit"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute V4 pipeline audit on regression fixture.")
    parser.add_argument("--fixture-dir", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--model", default=None)
    parser.add_argument("--offline", action="store_true", help="Skip live Bedrock calls.")
    args = parser.parse_args(argv)

    fixture_dir: Path = args.fixture_dir.resolve()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    q_dir = fixture_dir / "questions"
    a_dir = fixture_dir / "answers"
    q_lines, q_mmd, _q_mmd_path, q_images_dir = load_pack(q_dir)
    a_lines, a_mmd, _a_mmd_path, a_images_dir = load_pack(a_dir)
    _, q_refs = rewrite_mmd_image_refs(q_mmd)
    _, a_refs = rewrite_mmd_image_refs(a_mmd)
    q_by_name, _, _ = map_images(q_images_dir, q_refs)
    a_by_name, _, _ = map_images(a_images_dir, a_refs)
    syllabus = load_syllabus(DEFAULT_SYLLABUS)
    baseline = json.loads((fixture_dir / "mapping.json").read_text(encoding="utf-8"))
    gt = json.loads(args.ground_truth.read_text(encoding="utf-8"))

    # Render question pages into scratch under audit dir (never mutate original fixture!)
    render_cache = out_dir / "_page_renders_cache"
    q_page_renders = render_pdf_pages(q_dir / "source.pdf", [1, 2], render_cache / "questions")
    a_page_renders = {
        i: a_dir / "page_renders" / f"source_page_{i}.jpg"
        for i in (1, 2, 3)
        if (a_dir / "page_renders" / f"source_page_{i}.jpg").is_file()
    }

    debug_calls: list[dict[str, Any]] = []
    client = None
    model_profile = None
    verifier = None
    provider_status: dict[str, Any] = {
        "mode": "offline" if args.offline else "live_provider_attempted",
        "aws_profile": aws_profile(),
        "aws_region": aws_region(),
        "model_key": None,
        "model_id": None,
        "provider_backed_succeeded": False,
        "provider_error": None,
    }

    if not args.offline:
        try:
            model_key = resolve_model_key(args.model)
            model_profile = get_profile(model_key)
            sess = bedrock_session(aws_profile(), aws_region())
            client = runtime_client(sess)
            verifier = VisualVerifier(
                client=client,
                model_profile=model_profile,
                debug_calls=debug_calls,
                budget=VerificationBudget(max_calls=12, deadline_seconds=300.0),
            )
            provider_status["model_key"] = model_key
            provider_status["model_id"] = model_profile.model_id
        except Exception as exc:
            provider_status["provider_error"] = f"{exc.__class__.__name__}: {exc}"
            print(f"Provider init failed ({provider_status['provider_error']}); continuing offline.", flush=True)

    t_start = time.monotonic()
    stage_a = run_v4_stages_a(
        submission_id="Physics_test_68ddff8a_v4_audit",
        input_mode="separate",
        question_mmd=q_mmd,
        question_lines=q_lines,
        question_images_dir=q_images_dir,
        question_page_renders=q_page_renders,
        answer_mmd=a_mmd,
        answer_lines=a_lines,
        answer_images_dir=a_images_dir,
        answer_page_renders=a_page_renders,
        syllabus=syllabus,
        subject_hint="Physics",
        verifier=verifier,
        recovered_crops_dir=render_cache / "recovered_crops",
        question_pack_dir=str(q_dir),
        answer_pack_dir=str(a_dir),
        debug_calls=debug_calls,
    )

    # Check whether any live provider calls actually succeeded during Stage A visual recovery
    successful_visual_calls = [c for c in debug_calls if not c.get("error") and c.get("usage")]
    if successful_visual_calls:
        provider_status["provider_backed_succeeded"] = True
        provider_status["mode"] = "live_provider_backed"
    elif not args.offline and not provider_status["provider_error"]:
        # Capture any visual verifier failure messages from recovery history
        provider_status["provider_error"] = "No provider-backed visual calls succeeded; check network/credentials."

    # Stage B & Stage C execution (gated on Stage A4!)
    eval_payload: dict[str, Any]
    profile_payload: dict[str, Any]
    stage_b_ms = 0.0
    stage_c_ms = 0.0

    if not stage_a.validation_final.evaluation_allowed:
        eval_payload = {
            "evaluation_blocked": True,
            "validation_status": stage_a.validation_final.validation_status,
            "reason": "Blocked by mandatory Stage A4 verification gate.",
            "errors": [e.model_dump() for e in stage_a.validation_final.errors],
        }
        profile_payload = {
            "learning_profile_blocked": True,
            "reason": "Blocked because Stage B evaluation was blocked by Stage A4 validation.",
        }
    elif client is not None and model_profile is not None and provider_status["provider_backed_succeeded"]:
        tb0 = time.monotonic()
        evaluated: list[EvaluatedQuestion] = []
        for unit in stage_a.mapping_final.mapped_units:
            pkg = mapped_unit_to_stage_b_package(unit)
            ev_q, _warns = stage_b_evaluate_question(
                client,
                [model_profile],
                extracted=pkg,
                syllabus=syllabus,
                answer_key=None,
                by_name=a_by_name,
                question_by_name=q_by_name,
                page_renders=a_page_renders,
                debug_calls=debug_calls,
            )
            evaluated.append(ev_q)
        stage_b_ms = round((time.monotonic() - tb0) * 1000, 1)
        eval_payload = {
            "execution_mode": "live_provider_backed",
            "model_id": model_profile.model_id,
            "evaluation_blocked": False,
            "unit_count": len(evaluated),
            "questions": [evaluated_to_compat_question(q) for q in evaluated],
        }
        tc0 = time.monotonic()
        profile, p_warns = stage_c_profile(
            client,
            [model_profile],
            evaluated=evaluated,
            syllabus=syllabus,
            debug_calls=debug_calls,
        )
        stage_c_ms = round((time.monotonic() - tc0) * 1000, 1)
        profile_payload = {
            "execution_mode": "live_provider_backed",
            "model_id": model_profile.model_id,
            "validation_status": stage_a.validation_final.validation_status,
            "is_provisional": stage_a.validation_final.validation_status != "passed",
            "profile_warnings": p_warns,
            "profile": profile.model_dump(),
        }
    else:
        eval_payload = {
            "execution_mode": "offline_replay_no_provider",
            "evaluation_blocked": False,
            "evaluation_skipped_reason": provider_status["provider_error"] or "Offline mode requested",
            "stage_b_ready_packages": [
                mapped_unit_to_stage_b_package(u) for u in stage_a.mapping_final.mapped_units
            ],
        }
        profile_payload = {
            "execution_mode": "offline_replay_no_provider",
            "learning_profile_skipped_reason": provider_status["provider_error"] or "Offline mode requested",
            "assessment_coverage": stage_a.validation_final.coverage_metrics,
        }

    total_ms = round((time.monotonic() - t_start) * 1000, 1)
    stage_a.stage_timings_ms["Stage_B_eval_ms"] = stage_b_ms
    stage_a.stage_timings_ms["Stage_C_profile_ms"] = stage_c_ms
    stage_a.stage_timings_ms["Total_pipeline_ms"] = total_ms

    # Recompute operational metrics with full Stage B & C model calls included
    from app.analysis.metrics import compute_operational_metrics
    perf_metrics = compute_operational_metrics(
        questions=stage_a.question_inventory_final,
        answers=stage_a.answer_inventory_final,
        mapping=stage_a.mapping_final,
        validation=stage_a.validation_final,
        recovery_history=stage_a.recovery_history,
        model_calls=debug_calls,
        stage_timings_ms=stage_a.stage_timings_ms,
    )
    perf_metrics["provider_execution"] = provider_status

    regression_cmp = score_against_ground_truth(
        ground_truth=gt,
        baseline_mapping=baseline,
        questions=stage_a.question_inventory_final,
        mapping=stage_a.mapping_final,
        validation=stage_a.validation_final,
    )
    regression_cmp["provider_execution"] = provider_status

    # Write all structured audit artifacts
    _write_json(out_dir / "02_question_document_normalized.json", stage_a.question_doc.model_dump())
    _write_json(out_dir / "03_answer_document_normalized.json", stage_a.answer_doc.model_dump())
    _write_json(out_dir / "04_question_inventory.json", stage_a.question_inventory_initial.model_dump())
    _write_json(out_dir / "05_answer_inventory.json", stage_a.answer_inventory_initial.model_dump())
    _write_json(
        out_dir / "06_mapping_candidates.json",
        {
            "mapping_version": stage_a.mapping_final.mapping_version,
            "candidates": [c.model_dump() for c in stage_a.mapping_final.candidates],
            "unmapped_answers": stage_a.mapping_final.unmapped_answers,
            "merged_continuations": stage_a.mapping_final.merged_continuations,
        },
    )
    _write_json(out_dir / "07_mapping_before_validation.json", stage_a.mapping_before_validation.model_dump())
    _write_json(out_dir / "08_mapping_validation.json", stage_a.validation_initial.model_dump())
    _write_json(out_dir / "09_recovery_history.json", stage_a.recovery_history)
    _write_json(out_dir / "10_question_inventory_final.json", stage_a.question_inventory_final.model_dump())
    _write_json(out_dir / "11_answer_inventory_final.json", stage_a.answer_inventory_final.model_dump())
    _write_json(out_dir / "12_mapping_final.json", stage_a.mapping_final.model_dump())
    _write_json(out_dir / "13_mapping_final_validation.json", stage_a.validation_final.model_dump())
    _write_json(out_dir / "14_evidence_manifest.json", stage_a.evidence_manifest)
    _write_json(out_dir / "15_evaluation.json", eval_payload)
    _write_json(out_dir / "16_learning_profile.json", profile_payload)
    _write_json(out_dir / "17_regression_comparison.json", regression_cmp)
    _write_json(out_dir / "19_performance_metrics.json", perf_metrics)
    _write_json(
        out_dir / "21_pipeline_execution_trace.json",
        {
            "provider_execution": provider_status,
            "stage_trace": stage_a.execution_trace,
            "model_calls": debug_calls,
            "stage_timings_ms": stage_a.stage_timings_ms,
        },
    )

    print("Audit run complete:", json.dumps(provider_status), flush=True)
    print("Regression summary:", json.dumps(regression_cmp["summary_metrics"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
