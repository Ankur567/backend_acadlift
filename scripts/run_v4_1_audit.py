"""AcadLift V4.1 Live Regression Audit Runner.

Executes the exact shared V4.1 pipeline (`app.analysis.pipeline_v4_1.run_v4_1_pipeline`)
against the read-only Physics examination fixture (`backend/output/Physics_test_68ddff8a/`)
using live AWS Bedrock (default: nova-pro / apac.amazon.nova-pro-v1:0), measures actual
latency, token usage, and estimated USD cost against the V4 baseline, and writes
all structured JSON audit artifacts to `artifacts/acadlift_v4_1_audit/`.

Does NOT modify or overwrite the original fixture directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.analysis.bedrock import get_profile, resolve_model_key, runtime_client  # noqa: E402
from app.analysis.bedrock import session as bedrock_session  # noqa: E402
from app.analysis.metrics import score_against_ground_truth  # noqa: E402
from app.analysis.pipeline_v4_1 import run_v4_1_pipeline  # noqa: E402
from app.analysis.runner import load_syllabus, render_pdf_pages  # noqa: E402
from app.analysis.visual_verifier import VisualVerifier  # noqa: E402
from app.core.config import DEFAULT_SYLLABUS, aws_profile, aws_region  # noqa: E402

DEFAULT_FIXTURE = BACKEND_ROOT / "output" / "Physics_test_68ddff8a"
DEFAULT_GT = BACKEND_ROOT / "tests" / "fixtures" / "physics_exam_ground_truth.json"
DEFAULT_V4_AUDIT = REPO_ROOT / "artifacts" / "acadlift_mapping_audit"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "acadlift_v4_1_audit"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AcadLift V4.1 live regression audit.")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--v4-baseline", type=Path, default=DEFAULT_V4_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default="nova-pro")
    parser.add_argument("--offline", action="store_true", help="Run without live Bedrock calls")
    parser.add_argument("--use-cache", action="store_true", help="Allow B0 reference cache hit")
    args = parser.parse_args(argv)

    fixture_dir: Path = args.fixture.resolve()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    q_mmd = next((fixture_dir / "questions" / "mmd").glob("*.mmd")).read_text(encoding="utf-8")
    a_mmd = next((fixture_dir / "answers" / "mmd").glob("*.mmd")).read_text(encoding="utf-8")
    q_lines = json.loads((fixture_dir / "questions" / "lines.json").read_text(encoding="utf-8"))
    a_lines = json.loads((fixture_dir / "answers" / "lines.json").read_text(encoding="utf-8"))
    baseline_v3 = json.loads((fixture_dir / "mapping.json").read_text(encoding="utf-8"))
    gt = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    syllabus = load_syllabus(DEFAULT_SYLLABUS)

    work_dir = Path(tempfile.mkdtemp(prefix="acadlift_v4_1_audit_"))
    try:
        # Render question paper pages cleanly into work_dir (read-only fixture untouched!)
        q_renders = render_pdf_pages(
            fixture_dir / "questions" / "source.pdf",
            [1, 2],
            work_dir / "question_page_renders",
            dpi=150,
        )
        # Render high-res answer pages into work_dir (180 DPI for sharp handwriting!)
        a_renders = render_pdf_pages(
            fixture_dir / "answers" / "source.pdf",
            [1, 2, 3],
            work_dir / "page_renders",
            dpi=180,
        )

        debug_calls: list[dict[str, Any]] = []
        client = None
        profile = None
        execution_mode = "offline"

        if not args.offline:
            resolved = resolve_model_key(args.model, allow_global=False)
            profile = get_profile(resolved)
            sess = bedrock_session(aws_profile(), aws_region())
            client = runtime_client(sess)
            execution_mode = "live_bedrock"
            print(f"[V4.1 Audit] Live Bedrock model: {profile.key} ({profile.model_id})", flush=True)

        verifier = VisualVerifier(
            client=client,
            model_profile=profile,
            debug_calls=debug_calls,
        )

        t_start = time.monotonic()
        res = run_v4_1_pipeline(
            submission_id="Physics_test_68ddff8a_v4_1",
            input_mode="separate",
            question_mmd=q_mmd,
            question_lines=q_lines,
            question_images_dir=fixture_dir / "questions" / "mmd" / "images",
            question_page_renders=q_renders,
            answer_mmd=a_mmd,
            answer_lines=a_lines,
            answer_images_dir=fixture_dir / "answers" / "mmd" / "images",
            answer_page_renders=a_renders,
            work_dir=work_dir,
            syllabus=syllabus,
            subject_hint="Physics",
            board_hint="ICSE",
            exam_title="ICSE Class X Physics — Unit Examination",
            verifier=verifier,
            client=client,
            model_profile=profile,
            debug_calls=debug_calls,
            question_pack_dir=str(fixture_dir / "questions"),
            answer_pack_dir=str(fixture_dir / "answers"),
            cache_dir=work_dir / "b0_cache",
            use_reference_cache=args.use_cache,
            max_eval_workers=4,
            on_status=lambda phase, msg: print(f"  [{phase}] {msg}", flush=True),
        )
        total_wall_sec = round(time.monotonic() - t_start, 2)

        # Persist rendered pages & answer crops into audit media folder for reproducible viewer preview
        media_dir = out_dir / "_rendered_media"
        for sub in ("page_renders", "question_page_renders", "answer_crops"):
            src = work_dir / sub
            if src.is_dir():
                dst = media_dir / sub
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)

        # Write all mandatory structured JSON artifacts (02 through 22)
        _write_json(out_dir / "02_question_inventory_final.json", res.stage_a.question_inventory_final.model_dump())
        _write_json(out_dir / "03_answer_inventory_final.json", res.stage_a.answer_inventory_final.model_dump())
        _write_json(out_dir / "04_correction_reconciliation.json", res.correction_reconciliation)
        _write_json(out_dir / "05_transcription_verification.json", res.transcription_verification)
        _write_json(out_dir / "06_mapping_final.json", res.stage_a.mapping_final.model_dump())
        _write_json(out_dir / "07_multidimensional_validation.json", res.multidim_validation.model_dump())
        _write_json(
            out_dir / "08_curriculum_classification.json",
            {k: v.model_dump() for k, v in res.classifications.items()},
        )
        _write_json(
            out_dir / "09_reference_solutions.json",
            {k: v.model_dump() for k, v in res.reference_solutions.items()},
        )
        _write_json(
            out_dir / "10_rubric_inventory.json",
            {
                qid: [r.model_dump() for r in sol.rubric_requirements]
                for qid, sol in res.reference_solutions.items()
            },
        )
        _write_json(out_dir / "11_evaluation_raw.json", [e.model_dump() for e in res.evaluations_raw])
        _write_json(out_dir / "12_evaluation_validation.json", res.evaluation_validation.model_dump())
        _write_json(out_dir / "13_evaluation_final.json", [e.model_dump() for e in res.evaluations_final])
        _write_json(out_dir / "14_learning_observations.json", [o.model_dump() for o in res.observations])
        _write_json(out_dir / "15_learning_profile_raw.json", res.learning_profile_raw.model_dump())
        _write_json(out_dir / "16_learning_profile_validation.json", res.learning_profile_validation.model_dump())
        _write_json(out_dir / "17_learning_profile_final.json", res.learning_profile_final.model_dump())
        _write_json(out_dir / "18_evidence_manifest.json", res.stage_a.evidence_manifest)

        # 19_regression_comparison.json (V3 vs V4 vs V4.1!)
        gt_score = score_against_ground_truth(
            ground_truth=gt,
            baseline_mapping=baseline_v3,
            questions=res.stage_a.question_inventory_final,
            mapping=res.stage_a.mapping_final,
            validation=res.stage_a.validation_final,
        )
        v4_eval_path = args.v4_baseline / "15_evaluation.json"
        v4_eval_by_q: dict[str, dict[str, Any]] = {}
        if v4_eval_path.is_file():
            raw_v4 = json.loads(v4_eval_path.read_text(encoding="utf-8"))
            v4_items = raw_v4.get("questions", []) if isinstance(raw_v4, dict) else (raw_v4 if isinstance(raw_v4, list) else [])
            for item in v4_items:
                if isinstance(item, dict):
                    v4_eval_by_q[str(item.get("number") or "")] = item

        v41_by_q = {q.question_id: q for q in res.frontend_response.questions}
        eval_diff = []
        for qid in [q.question_id for q in res.frontend_response.questions]:
            q41 = v41_by_q[qid]
            q4 = v4_eval_by_q.get(qid, {})
            eval_diff.append(
                {
                    "question_id": qid,
                    "v4_status": q4.get("status"),
                    "v4_1_outcome_category": q41.outcome_category,
                    "v4_1_answer_state": q41.answer_state,
                    "v4_1_verification_state": q41.verification_state,
                    "v4_topics": q4.get("topics") or [],
                    "v4_1_curriculum": f"{q41.chapter} -> {q41.subtopic}",
                    "v4_1_needs_review": q41.needs_teacher_review,
                    "v4_1_student_final_response": q41.student_final_response,
                    "v4_1_expected_option": q41.expected_option,
                    "v4_1_student_selected_option": q41.student_selected_option,
                }
            )
        _write_json(
            out_dir / "19_regression_comparison.json",
            {
                "execution_mode": execution_mode,
                "structural_ground_truth_score": gt_score,
                "v4_vs_v4_1_question_comparison": eval_diff,
                "v4_1_counts": res.frontend_response.counts.model_dump(),
                "b1_validation_status": res.evaluation_validation.validation_status,
                "c1_validation_status": res.learning_profile_validation.validation_status,
            },
        )

        # 20_performance_comparison.json (Actual measured V4 vs V4.1!)
        v4_perf = {}
        v4_perf_path = args.v4_baseline / "19_performance_metrics.json"
        if v4_perf_path.is_file():
            v4_perf = json.loads(v4_perf_path.read_text(encoding="utf-8"))

        total_in = sum(int((c.get("usage") or {}).get("inputTokens") or 0) for c in debug_calls)
        total_out = sum(int((c.get("usage") or {}).get("outputTokens") or 0) for c in debug_calls)
        total_tok = sum(int((c.get("usage") or {}).get("totalTokens") or 0) for c in debug_calls)
        total_cost = round(sum(float(c.get("estimated_cost_usd") or 0.0) for c in debug_calls), 6)

        stage_breakdown: dict[str, dict[str, Any]] = {}
        for c in debug_calls:
            st = str(c.get("stage") or "unknown")
            bucket = (
                "stage_a_visual_verify"
                if st.startswith("visual_verify") or st.startswith("map_resolve")
                else (
                    "stage_a4_high_res_reconcile"
                    if st.startswith("high_res_verify")
                    else (
                        "stage_b0_reference_solutions"
                        if st.startswith("stage_b0")
                        else (
                            "stage_b_evaluation"
                            if st.startswith("stage_b_")
                            else "stage_c_learning_intelligence"
                        )
                    )
                )
            )
            entry = stage_breakdown.setdefault(
                bucket,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0, "sum_latency_ms": 0.0},
            )
            u = c.get("usage") or {}
            entry["calls"] += 1
            entry["input_tokens"] += int(u.get("inputTokens") or 0)
            entry["output_tokens"] += int(u.get("outputTokens") or 0)
            entry["total_tokens"] += int(u.get("totalTokens") or 0)
            entry["cost_usd"] = round(entry["cost_usd"] + float(c.get("estimated_cost_usd") or 0.0), 6)
            entry["sum_latency_ms"] = round(entry["sum_latency_ms"] + float(c.get("latency_ms") or 0.0), 1)

        v4_usage = v4_perf.get("model_usage") if isinstance(v4_perf.get("model_usage"), dict) else {}
        v4_tok_obj = v4_usage.get("tokens") if isinstance(v4_usage.get("tokens"), dict) else {}
        v4_timings = v4_perf.get("stage_timings_ms") if isinstance(v4_perf.get("stage_timings_ms"), dict) else {}
        v4_calls = v4_usage.get("invocation_count") or v4_perf.get("model_call_count")
        v4_tokens = v4_tok_obj.get("totalTokens") or v4_perf.get("total_tokens")
        v4_cost = v4_usage.get("estimated_cost_usd") or v4_perf.get("estimated_cost_usd")
        v4_wall = (
            round(float(v4_timings["Total_pipeline_ms"]) / 1000.0, 2)
            if v4_timings.get("Total_pipeline_ms")
            else v4_perf.get("total_wall_seconds")
        )

        _write_json(
            out_dir / "20_performance_comparison.json",
            {
                "execution_mode": execution_mode,
                "model_id": profile.model_id if profile else "offline",
                "v4_baseline_measured": {
                    "model_calls": v4_calls,
                    "total_tokens": v4_tokens,
                    "estimated_cost_usd": v4_cost,
                    "wall_clock_seconds": v4_wall,
                },
                "v4_1_measured": {
                    "model_calls": len(debug_calls),
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "total_tokens": total_tok,
                    "estimated_cost_usd": total_cost,
                    "wall_clock_seconds": total_wall_sec,
                    "stage_timings_ms": res.stage_timings_ms,
                    "stage_call_breakdown": stage_breakdown,
                    "per_call_log": debug_calls,
                },
                "delta_vs_v4": {
                    "wall_clock_delta_sec": round(total_wall_sec - float(v4_wall), 2) if v4_wall else None,
                    "wall_clock_speedup_pct": round((1.0 - total_wall_sec / float(v4_wall)) * 100.0, 1) if v4_wall else None,
                    "token_delta": (total_tok - int(v4_tokens)) if v4_tokens else None,
                    "token_reduction_pct": round((1.0 - total_tok / float(v4_tokens)) * 100.0, 1) if v4_tokens else None,
                    "cost_delta_usd": round(total_cost - float(v4_cost), 6) if v4_cost else None,
                    "cost_reduction_pct": round((1.0 - total_cost / float(v4_cost)) * 100.0, 1) if v4_cost else None,
                },
            },
        )

        _write_json(
            out_dir / "21_pipeline_execution_trace.json",
            {
                "execution_mode": execution_mode,
                "wall_clock_seconds": total_wall_sec,
                "stage_timings_ms": res.stage_timings_ms,
                "trace": res.execution_trace,
            },
        )
        _write_json(out_dir / "22_frontend_analysis_response.json", res.frontend_response.model_dump())

        print(
            f"[V4.1 Audit] Complete in {total_wall_sec}s | calls={len(debug_calls)} | tokens={total_tok} | "
            f"cost=${total_cost:.4f} | readiness={res.multidim_validation.evaluation_readiness} | "
            f"b1={res.evaluation_validation.validation_status} | c1={res.learning_profile_validation.validation_status}",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
