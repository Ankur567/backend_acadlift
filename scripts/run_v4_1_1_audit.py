"""AcadLift V4.1.1 Live Regression Audit Runner.

Executes the shared V4.1.1 pipeline (`app.analysis.pipeline_v4_1.run_v4_1_pipeline`)
against the read-only Physics examination fixture (`backend/output/Physics_test_68ddff8a/`)
using live AWS Bedrock (`apac.amazon.nova-pro-v1:0`), compares V4 -> V4.1 -> V4.1.1 across
reference integrity, numerical verification, teacher-score verification, taxonomy precision,
evaluation/learning-profile grounding, and runtime/cost metrics, and writes all required
artifacts into `artifacts/acadlift_v4_1_1_audit/`.

Does NOT modify the original fixture directory and strips any student PII from outputs.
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
DEFAULT_V41_AUDIT = REPO_ROOT / "artifacts" / "acadlift_v4_1_audit"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "acadlift_v4_1_1_audit"
PREVIEW_DIR = REPO_ROOT / "frontend" / "public" / "samples" / "v4-1-preview"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _update_preview_fixture(
    *,
    frontend_payload: dict[str, Any],
    work_dir: Path,
) -> None:
    """Refresh PII-redacted sample-v41 preview payload & rendered media for browser inspection."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("page_renders", "question_page_renders", "answer_crops"):
        src = work_dir / sub
        if src.is_dir():
            dst = PREVIEW_DIR / sub
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    preview_fe = json.loads(json.dumps(frontend_payload))
    preview_fe["submission_id"] = "sample-v41"
    for p in preview_fe.get("documents", {}).get("answer_pages", []):
        if isinstance(p, dict) and p.get("file") and not str(p["file"]).startswith("/samples/"):
            p["file"] = f"/samples/v4-1-preview/{p['file']}"
    for p in preview_fe.get("documents", {}).get("question_pages", []):
        if isinstance(p, dict) and p.get("file") and not str(p["file"]).startswith("/samples/"):
            p["file"] = f"/samples/v4-1-preview/{p['file']}"
    for q in preview_fe.get("questions", []):
        for reg in q.get("answer_evidence_regions", []):
            if reg.get("crop_file") and not str(reg["crop_file"]).startswith("/samples/"):
                reg["crop_file"] = f"/samples/v4-1-preview/{reg['crop_file']}"

    sample_submission = {
        "id": "sample-v41",
        "status": "manual_review_required" if preview_fe["counts"]["requires_review"] > 0 else "completed",
        "message": "AcadLift V4.1.1 verified sample analysis",
        "workflow_version": preview_fe.get("analysis_version", "4.1.1"),
        "manifest": {
            "assessment_name": "ICSE Class X Physics — Unit Examination",
            "subject": "Physics",
            "board": "ICSE",
            "class_name": "Class X",
            "input_mode": "separate",
        },
        "report": {
            "workflow_version": preview_fe.get("analysis_version", "4.1.1"),
            "student_name": None,
            "subject_guess": "Physics",
            "class_level": "Class X",
            "is_provisional": preview_fe.get("is_provisional", False),
            "evaluation_readiness": preview_fe.get("evaluation_readiness", "ready"),
            "v4_1": preview_fe,
        },
    }
    _write_json(PREVIEW_DIR / "submission.json", sample_submission)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AcadLift V4.1.1 live regression audit.")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GT)
    parser.add_argument("--v4-baseline", type=Path, default=DEFAULT_V4_AUDIT)
    parser.add_argument("--v41-baseline", type=Path, default=DEFAULT_V41_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default="nova-pro")
    parser.add_argument("--offline", action="store_true", help="Run without live Bedrock calls")
    parser.add_argument("--use-cache", action="store_true", help="Allow validated B0.1 reference cache hit")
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

    v41_refs_before = {}
    v41_refs_path = args.v41_baseline / "09_reference_solutions.json"
    if v41_refs_path.is_file():
        v41_refs_before = json.loads(v41_refs_path.read_text(encoding="utf-8"))

    v41_fe_before = {}
    v41_fe_path = args.v41_baseline / "22_frontend_analysis_response.json"
    if v41_fe_path.is_file():
        v41_fe_before = json.loads(v41_fe_path.read_text(encoding="utf-8"))

    v41_perf_before = {}
    v41_perf_path = args.v41_baseline / "20_performance_comparison.json"
    if v41_perf_path.is_file():
        v41_perf_before = json.loads(v41_perf_path.read_text(encoding="utf-8"))

    work_dir = Path(tempfile.mkdtemp(prefix="acadlift_v4_1_1_audit_"))
    try:
        q_renders = render_pdf_pages(
            fixture_dir / "questions" / "source.pdf",
            [1, 2],
            work_dir / "question_page_renders",
            dpi=150,
        )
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
            print(f"[V4.1.1 Audit] Live Bedrock model: {profile.key} ({profile.model_id})", flush=True)

        verifier = VisualVerifier(
            client=client,
            model_profile=profile,
            debug_calls=debug_calls,
        )

        t_start = time.monotonic()
        res = run_v4_1_pipeline(
            submission_id="Physics_test_68ddff8a_v4_1_1",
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

        # Write all required V4.1.1 audit artifacts
        _write_json(
            out_dir / "reference_solutions_before.json",
            {
                "v4_1_baseline_references": v41_refs_before,
                "v4_1_1_raw_pre_b0_1": {k: v.model_dump() for k, v in res.reference_solutions_raw.items()},
            },
        )
        _write_json(
            out_dir / "reference_solutions_after.json",
            {k: v.model_dump() for k, v in res.reference_solutions.items()},
        )
        _write_json(out_dir / "reference_validation.json", res.reference_validation.model_dump())
        _write_json(out_dir / "numerical_verification.json", res.reference_validation.numerical_checks)
        _write_json(out_dir / "teacher_marks_verification.json", res.teacher_marks_verification.model_dump())
        _write_json(
            out_dir / "graphical_mcq_selections.json",
            {k: v.model_dump() for k, v in res.graphical_mcq_selections.items()},
        )
        _write_json(out_dir / "correction_reconciliation.json", res.correction_reconciliation)
        _write_json(out_dir / "transcription_verification.json", res.transcription_verification)
        _write_json(
            out_dir / "curriculum_classification.json",
            {k: v.model_dump() for k, v in res.classifications.items()},
        )
        _write_json(out_dir / "evaluation_final.json", [e.model_dump() for e in res.evaluations_final])
        _write_json(out_dir / "evaluation_validation.json", res.evaluation_validation.model_dump())
        _write_json(out_dir / "learning_observations.json", [o.model_dump() for o in res.observations])
        _write_json(out_dir / "learning_profile_final.json", res.learning_profile_final.model_dump())
        _write_json(out_dir / "learning_profile_validation.json", res.learning_profile_validation.model_dump())
        _write_json(out_dir / "frontend_analysis_response.json", res.frontend_response.model_dump())

        # Refresh PII-redacted preview fixture for live browser verification
        _update_preview_fixture(
            frontend_payload=res.frontend_response.model_dump(),
            work_dir=work_dir,
        )

        # Regression comparison (V3 vs V4 vs V4.1 vs V4.1.1)
        gt_score = score_against_ground_truth(
            ground_truth=gt,
            baseline_mapping=baseline_v3,
            questions=res.stage_a.question_inventory_final,
            mapping=res.stage_a.mapping_final,
            validation=res.stage_a.validation_final,
        )
        v41_q_by_id = {
            q["question_id"]: q for q in (v41_fe_before.get("questions") or []) if isinstance(q, dict)
        }
        v411_by_q = {q.question_id: q for q in res.frontend_response.questions}

        per_q_comp = []
        for q in res.frontend_response.questions:
            qid = q.question_id
            prev = v41_q_by_id.get(qid, {})
            ref_before = v41_refs_before.get(qid, {})
            ref_after = res.reference_solutions.get(qid)
            per_q_comp.append(
                {
                    "question_id": qid,
                    "v4_1_reference_answer": ref_before.get("expected_answer"),
                    "v4_1_1_reference_answer": ref_after.expected_answer if ref_after else None,
                    "v4_1_1_reference_state": ref_after.verification_state if ref_after else None,
                    "v4_1_curriculum_id": prev.get("curriculum_topic_id"),
                    "v4_1_1_curriculum_id": q.curriculum_topic_id,
                    "v4_1_outcome": prev.get("outcome_category"),
                    "v4_1_1_outcome": q.outcome_category,
                    "v4_1_answer_state": prev.get("answer_state"),
                    "v4_1_1_answer_state": q.answer_state,
                    "v4_1_needs_review": prev.get("needs_teacher_review"),
                    "v4_1_1_needs_review": q.needs_teacher_review,
                }
            )

        _write_json(
            out_dir / "regression_comparison.json",
            {
                "execution_mode": execution_mode,
                "structural_ground_truth_score": gt_score,
                "official_score_comparison": {
                    "v4_1": v41_fe_before.get("official_score"),
                    "v4_1_1": res.frontend_response.official_score,
                    "v4_1_1_verification": res.teacher_marks_verification.model_dump(),
                },
                "counts_comparison": {
                    "v4_1": v41_fe_before.get("counts"),
                    "v4_1_1": res.frontend_response.counts.model_dump(),
                },
                "reference_validation_summary": {
                    "status": res.reference_validation.validation_status,
                    "validated": res.reference_validation.validated_count,
                    "repaired": res.reference_validation.repaired_count,
                    "conflicting_or_review": res.reference_validation.conflicting_or_review_count,
                    "cacheable": res.reference_validation.cacheable,
                    "issue_codes": [i.rule_code for i in res.reference_validation.issues],
                },
                "evaluation_validation_status": res.evaluation_validation.validation_status,
                "learning_profile_validation_status": res.learning_profile_validation.validation_status,
                "per_question_v4_1_vs_v4_1_1": per_q_comp,
            },
        )

        # Performance comparison (V4 vs V4.1 vs V4.1.1)
        total_in = sum(int((c.get("usage") or {}).get("inputTokens") or 0) for c in debug_calls)
        total_out = sum(int((c.get("usage") or {}).get("outputTokens") or 0) for c in debug_calls)
        total_tok = sum(int((c.get("usage") or {}).get("totalTokens") or 0) for c in debug_calls)
        total_cost = round(sum(float(c.get("estimated_cost_usd") or 0.0) for c in debug_calls), 6)

        stage_breakdown: dict[str, dict[str, Any]] = {}
        for c in debug_calls:
            st = str(c.get("stage") or "unknown")
            if st.startswith("visual_verify") or st.startswith("map_resolve"):
                bucket = "stage_a_visual_verify"
            elif st.startswith("high_res_verify") or st.startswith("verify_header") or st.startswith("graphical_mcq"):
                bucket = "stage_a4_targeted_verification"
            elif st.startswith("stage_b0_1"):
                bucket = "stage_b0_1_reference_validation"
            elif st.startswith("stage_b0"):
                bucket = "stage_b0_reference_solutions"
            elif st.startswith("stage_b_"):
                bucket = "stage_b_evaluation"
            else:
                bucket = "stage_c_learning_intelligence"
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

        v4_base = v41_perf_before.get("v4_baseline_measured") or {}
        v41_meas = v41_perf_before.get("v4_1_measured") or {}
        v41_wall = v41_meas.get("wall_clock_seconds")
        v41_tok = v41_meas.get("total_tokens")
        v41_cost = v41_meas.get("estimated_cost_usd")

        _write_json(
            out_dir / "performance_comparison.json",
            {
                "execution_mode": execution_mode,
                "model_id": profile.model_id if profile else "offline",
                "v4_baseline_measured": v4_base,
                "v4_1_baseline_measured": {
                    "model_calls": v41_meas.get("model_calls"),
                    "total_tokens": v41_tok,
                    "estimated_cost_usd": v41_cost,
                    "wall_clock_seconds": v41_wall,
                },
                "v4_1_1_measured": {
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
                "delta_vs_v4_1": {
                    "wall_clock_delta_sec": round(total_wall_sec - float(v41_wall), 2) if v41_wall else None,
                    "token_delta": (total_tok - int(v41_tok)) if v41_tok else None,
                    "cost_delta_usd": round(total_cost - float(v41_cost), 6) if v41_cost is not None else None,
                },
            },
        )
        _write_json(
            out_dir / "pipeline_execution_trace.json",
            {
                "execution_mode": execution_mode,
                "wall_clock_seconds": total_wall_sec,
                "stage_timings_ms": res.stage_timings_ms,
                "trace": res.execution_trace,
            },
        )

        print(
            f"[V4.1.1 Audit] Complete in {total_wall_sec}s | calls={len(debug_calls)} | tokens={total_tok} | "
            f"cost=${total_cost:.4f} | b0.1={res.reference_validation.validation_status} | "
            f"teacher_score={res.teacher_marks_verification.obtained_marks} ({res.teacher_marks_verification.verification_state}) | "
            f"b1={res.evaluation_validation.validation_status} | c1={res.learning_profile_validation.validation_status}",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
