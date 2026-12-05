"""Live AWS Bedrock V4.2 Phase 1 Regression Audit Runner (Mathematics + Physics).

Executes the exact production V4.1/V4.2 pipeline (`run_v4_1_pipeline`) against BOTH
read-only fixtures:
  1. ICSE Class X Mathematics (`backend/output/Math_paper_0a6428c2/`)
  2. ICSE Class X Physics (`backend/output/Physics_test_68ddff8a/`)

NEVER modifies either read-only fixture directory.
Writes all 25 numbered per-exam JSON artifacts + visual evidence copies +
`05_generalization_test_results.json` under `artifacts/acadlift_v4_2_phase_1/`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Ensure backend/ is on sys.path
BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Load backend/.env if present
env_file = BACKEND_ROOT / ".env"
if env_file.is_file():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

from app.analysis.bedrock import get_profile, runtime_client  # noqa: E402
from app.analysis.pipeline_v4_1 import run_v4_1_pipeline  # noqa: E402
from app.analysis.visual_verifier import VisualVerifier  # noqa: E402

AUDIT_ROOT = REPO_ROOT / "artifacts" / "acadlift_v4_2_phase_1"
MATH_FIXTURE = BACKEND_ROOT / "output" / "Math_paper_0a6428c2"
PHYSICS_FIXTURE = BACKEND_ROOT / "output" / "Physics_test_68ddff8a"
PHYSICS_V411_AUDIT = REPO_ROOT / "artifacts" / "acadlift_v4_1_1_audit"

_PII_PATTERNS = (
    (re.compile(r"\bPriyam\s+Maity\b", re.IGNORECASE), "[REDACTED_STUDENT_NAME]"),
    (re.compile(r"\bPriyam\b", re.IGNORECASE), "[REDACTED_STUDENT]"),
    (re.compile(r"\bMaity\b", re.IGNORECASE), "[REDACTED_STUDENT]"),
    (re.compile(r"\bRoll\s*No\.?\s*[:._-]*\s*27\b", re.IGNORECASE), "Roll No. [REDACTED]"),
)


def _redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        s = obj
        for pat, repl in _PII_PATTERNS:
            s = pat.sub(repl, s)
        return s
    if isinstance(obj, list):
        return [_redact_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _redact_obj(v) for k, v in obj.items()}
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    redacted = _redact_obj(payload)
    path.write_text(json.dumps(redacted, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_renders(directory: Path) -> dict[int, Path]:
    renders: dict[int, Path] = {}
    if not directory.is_dir():
        return renders
    for p in sorted(directory.iterdir()):
        if not p.is_file():
            continue
        m = re.search(r"page_(\d+)", p.name)
        if m:
            renders[int(m.group(1))] = p
    return renders


def _render_pdf_pages_if_needed(pdf_path: Path, existing: dict[int, Path], dest_dir: Path) -> dict[int, Path]:
    if existing or not pdf_path.is_file():
        return existing
    try:
        import fitz  # PyMuPDF

        dest_dir.mkdir(parents=True, exist_ok=True)
        out: dict[int, Path] = {}
        doc = fitz.open(str(pdf_path))
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=180)
            target = dest_dir / f"source_page_{idx}.jpg"
            pix.save(str(target))
            out[idx] = target
        doc.close()
        return out
    except Exception:
        return existing


def _run_one_exam(
    *,
    exam_key: str,
    fixture_dir: Path,
    out_dir: Path,
    client: Any,
    model_profile: Any,
    baseline_summary: dict[str, Any],
) -> dict[str, Any]:
    print(f"\n=== Running LIVE V4.2 Phase 1 audit for {exam_key.upper()} ===", flush=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    q_mmd = next((fixture_dir / "questions" / "mmd").rglob("*.mmd")).read_text(encoding="utf-8")
    a_mmd = next((fixture_dir / "answers" / "mmd").rglob("*.mmd")).read_text(encoding="utf-8")
    q_lines = json.loads((fixture_dir / "questions" / "lines.json").read_text(encoding="utf-8"))
    a_lines = json.loads((fixture_dir / "answers" / "lines.json").read_text(encoding="utf-8"))

    q_renders = _load_renders(fixture_dir / "answers" / "question_page_renders")
    if not q_renders:
        q_renders = _render_pdf_pages_if_needed(
            fixture_dir / "questions" / "source.pdf",
            q_renders,
            work_dir / "question_page_renders",
        )
    a_renders = _load_renders(fixture_dir / "answers" / "page_renders")
    if not a_renders:
        a_renders = _render_pdf_pages_if_needed(
            fixture_dir / "answers" / "source.pdf",
            a_renders,
            work_dir / "page_renders",
        )

    debug_calls: list[dict[str, Any]] = []
    verifier = VisualVerifier(
        client=client,
        model_profile=model_profile,
        debug_calls=debug_calls,
    )

    t0 = time.monotonic()
    res = run_v4_1_pipeline(
        submission_id=f"v42_phase1_{exam_key}",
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
        syllabus=None,
        subject_hint=None,  # Deliberately None so Preflight proves auto-detection with ZERO Physics fallback!
        board_hint="ICSE",
        exam_title=f"ICSE Class X {exam_key.title()} Pre-Annual Examination",
        client=client,
        model_profile=model_profile,
        verifier=verifier,
        debug_calls=debug_calls,
        cache_dir=work_dir / "ref_cache",
        use_reference_cache=False,
    )
    total_ms = round((time.monotonic() - t0) * 1000, 1)

    sa = res.stage_a
    q_init = sa.question_inventory_initial
    q_fin = sa.question_inventory_final
    a_raw = sa.answer_inventory_pre_recovery or sa.answer_inventory_initial
    a_fin = sa.answer_inventory_final
    mapping = sa.mapping_final
    val = sa.validation_final
    mv = res.multidim_validation
    readiness = sa.evaluation_readiness_decision
    budget_rep = sa.budget_report.model_dump() if sa.budget_report else {}

    # Write ALL 25 numbered JSON artifacts
    _write_json(out_dir / "01_exam_preflight.json", sa.preflight.model_dump() if sa.preflight else {})
    _write_json(out_dir / "02_question_document_normalized.json", sa.question_doc.model_dump())
    _write_json(out_dir / "03_answer_document_normalized.json", sa.answer_doc.model_dump())
    _write_json(out_dir / "04_question_sections.json", q_fin.sections)
    _write_json(out_dir / "05_question_inventory_raw.json", q_init.model_dump())
    _write_json(out_dir / "06_question_inventory_verified.json", q_fin.model_dump())
    _write_json(out_dir / "07_answer_inventory_raw.json", a_raw.model_dump())
    _write_json(
        out_dir / "08_answer_identifier_candidates.json",
        [
            {
                "answer_id": a.answer_id,
                "detected_question_label": a.detected_question_label,
                "normalized_question_label": a.normalized_question_label,
                "identifier_confidence": a.identifier_confidence,
                "identifier_candidates": a.identifier_candidates,
                "ocr_anomalies": a.ocr_anomalies,
            }
            for a in a_raw.answers
        ],
    )
    _write_json(
        out_dir / "09_answer_transformation_history.json",
        [ev.model_dump() for ev in sa.transformation_history],
    )
    _write_json(out_dir / "10_early_visual_recovery_report.json", sa.early_recovery_report)
    _write_json(out_dir / "11_answer_inventory_verified.json", a_fin.model_dump())
    _write_json(
        out_dir / "12_mathematical_working_records.json",
        [w.model_dump() for w in sa.mathematical_working],
    )
    _write_json(
        out_dir / "13_mcq_student_responses.json",
        [m.model_dump() for m in sa.mcq_student_responses],
    )
    _write_json(
        out_dir / "14_mapping_candidates.json",
        [c.model_dump() for c in mapping.candidates],
    )
    _write_json(out_dir / "15_mapping_final.json", mapping.model_dump())
    _write_json(out_dir / "16_marks_reconciliation.json", val.marks_reconciliation.model_dump())
    _write_json(out_dir / "17_multidimensional_validation.json", mv.model_dump())
    _write_json(
        out_dir / "18_evaluation_readiness_decision.json",
        readiness.model_dump() if readiness else {},
    )
    _write_json(out_dir / "19_verification_budget_report.json", budget_rep)
    _write_json(
        out_dir / "20_curriculum_classification.json",
        {k: v.model_dump() for k, v in res.classifications.items()},
    )
    _write_json(
        out_dir / "21_reference_validation_summary.json",
        {
            "validation_report": res.reference_validation.model_dump(),
            "per_question_summary": {
                qid: {
                    "verification_state": sol.verification_state,
                    "authority_status": sol.authority_status,
                    "expected_answer": sol.expected_answer[:240],
                    "correct_option_id": sol.correct_option_id,
                    "verification_issues": sol.verification_issues,
                }
                for qid, sol in res.reference_solutions.items()
            },
        },
    )

    physics_leaks = [
        qid
        for qid, c in res.classifications.items()
        if exam_key == "mathematics" and ("physics" in c.curriculum_topic_id.lower() or "electromagnetism" in c.chapter.lower() or "calorimetry" in c.chapter.lower())
    ]
    json_parse_errors = [
        c for c in debug_calls if "malformed json" in str(c.get("error") or "").lower()
    ]
    _write_json(
        out_dir / "22_downstream_containment_summary.json",
        {
            "detected_subject": sa.preflight.subject.value if sa.preflight else None,
            "physics_taxonomy_leak_count": len(physics_leaks),
            "physics_taxonomy_leaks": physics_leaks,
            "reference_validation_status": res.reference_validation.validation_status,
            "reference_cacheable": res.reference_validation.cacheable,
            "evaluation_readiness": readiness.evaluation_readiness if readiness else mv.evaluation_readiness,
            "publish_learning_profile": readiness.publish_learning_profile if readiness else True,
            "learning_profile_is_provisional": res.learning_profile_final.is_provisional,
            "teacher_marks_verification": res.teacher_marks_verification.model_dump(),
            "frontend_counts": res.frontend_response.counts.model_dump(),
            "json_parse_error_count": len(json_parse_errors),
        },
    )

    mcqs = [u for u in q_fin.assessable_units if u.question_type == "mcq"]
    answered_qids = sorted(mu.canonical_question_id for mu in mapping.mapped_units if mu.answer_state != "not_answered")
    unanswered_qids = sorted(mu.canonical_question_id for mu in mapping.mapped_units if mu.answer_state == "not_answered")
    current_metrics = {
        "detected_subject": sa.preflight.subject.value if sa.preflight else None,
        "sections_count": len(q_fin.sections),
        "parent_questions": len(q_fin.parent_questions),
        "assessable_units": len(q_fin.assessable_units),
        "mcq_count": len(mcqs),
        "total_mcq_options": sum(len(u.options) for u in mcqs),
        "declared_max_marks": val.marks_reconciliation.declared_max_marks,
        "computed_parent_marks": val.marks_reconciliation.computed_parent_marks,
        "marks_reconciled": val.marks_reconciliation.reconciled,
        "marks_reconciliation_status": val.marks_reconciliation.reconciliation_status,
        "extracted_answers": len(a_fin.answers),
        "unmapped_answers": len(mapping.unmapped_answers),
        "lost_answers": val.coverage_metrics.get("lost_answer_count", 0),
        "mapped_substantive_rate": val.coverage_metrics.get("mapped_substantive_rate", 1.0),
        "answered_unit_count": len(answered_qids),
        "unanswered_unit_count": len(unanswered_qids),
        "answered_qids": answered_qids,
        "unanswered_qids": unanswered_qids,
        "validation_status": val.validation_status,
        "readiness": readiness.evaluation_readiness if readiness else mv.evaluation_readiness,
        "physics_taxonomy_leaks": len(physics_leaks),
        "teacher_marks_obtained": res.teacher_marks_verification.obtained_marks,
        "teacher_marks_state": res.teacher_marks_verification.verification_state,
    }
    _write_json(
        out_dir / "23_regression_comparison.json",
        {
            "exam": exam_key,
            "baseline_v4_1_1": baseline_summary,
            "v4_2_phase_1": current_metrics,
        },
    )

    total_cost = round(sum(float(c.get("estimated_cost_usd") or 0.0) for c in debug_calls), 6)
    total_in_tok = sum(int((c.get("usage") or {}).get("inputTokens") or 0) for c in debug_calls)
    total_out_tok = sum(int((c.get("usage") or {}).get("outputTokens") or 0) for c in debug_calls)
    _write_json(
        out_dir / "24_performance_comparison.json",
        {
            "exam": exam_key,
            "model_id": model_profile.model_id,
            "total_wall_clock_ms": total_ms,
            "stage_timings_ms": {**sa.stage_timings_ms, **res.stage_timings_ms},
            "total_llm_calls": len(debug_calls),
            "verification_calls_used": budget_rep.get("total_calls_used", 0),
            "verification_call_cap": budget_rep.get("total_call_cap", 0),
            "verification_skipped_calls": budget_rep.get("total_skipped_calls", 0),
            "total_input_tokens": total_in_tok,
            "total_output_tokens": total_out_tok,
            "total_estimated_cost_usd": total_cost,
        },
    )
    _write_json(
        out_dir / "25_pipeline_execution_trace.json",
        {
            "stage_a_trace": sa.execution_trace,
            "v4_1_trace": res.execution_trace,
            "model_calls": debug_calls,
        },
    )

    # Copy visual evidence (question crops & renders; exclude cover-sheet PII pages only if desired — keep structural crops)
    vis_dir = out_dir / "visual_evidence"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for src_sub, dst_sub in [
        (fixture_dir / "questions" / "mmd" / "images", vis_dir / "question_crops"),
        (work_dir / "answer_crops", vis_dir / "answer_crops"),
    ]:
        if src_sub.is_dir():
            dst_sub.mkdir(parents=True, exist_ok=True)
            for f in sorted(src_sub.iterdir()):
                if f.is_file():
                    shutil.copy2(f, dst_sub / f.name)

    # Clean temp _work dir so audit package stays crisp
    shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"DONE {exam_key.upper()}: subject={current_metrics['detected_subject']}, "
        f"sections={current_metrics['sections_count']}, parents={current_metrics['parent_questions']}, "
        f"units={current_metrics['assessable_units']}, mcqs={current_metrics['mcq_count']}, "
        f"marks={current_metrics['computed_parent_marks']}/{current_metrics['declared_max_marks']}({current_metrics['marks_reconciliation_status']}), "
        f"answers={current_metrics['extracted_answers']}, unmapped={current_metrics['unmapped_answers']}, "
        f"answered={current_metrics['answered_unit_count']}, unanswered={current_metrics['unanswered_unit_count']}, "
        f"teacher_score={current_metrics['teacher_marks_obtained']}, calls={len(debug_calls)}, cost=${total_cost:.4f}, time={total_ms/1000:.1f}s",
        flush=True,
    )
    return current_metrics


def main() -> None:
    profile = get_profile("nova-pro")
    client = runtime_client()

    math_baseline = {
        "detected_subject": "Physics (wrong fallback)",
        "sections_count": 0,
        "parent_questions": 10,
        "assessable_units": 31,
        "mcq_count": 0,
        "total_mcq_options": 0,
        "declared_max_marks": 20.0,
        "computed_parent_marks": None,
        "marks_reconciled": True,  # false positive in V4.1.1!
        "marks_reconciliation_status": "false_reconciled",
        "extracted_answers": 13,
        "unmapped_answers": 7,
        "answered_unit_count": 6,
        "unanswered_unit_count": 25,
        "physics_taxonomy_leaks": 31,
    }
    physics_baseline = {
        "detected_subject": "Physics",
        "sections_count": 0,
        "parent_questions": 8,
        "assessable_units": 14,
        "mcq_count": 4,
        "total_mcq_options": 16,
        "declared_max_marks": 20.0,
        "computed_parent_marks": 20.0,
        "marks_reconciled": True,
        "marks_reconciliation_status": "reconciled",
        "extracted_answers": 11,
        "unmapped_answers": 0,
        "answered_unit_count": 11,
        "unanswered_unit_count": 3,
        "teacher_marks_obtained": 6.0,
    }

    only = set(sys.argv[1:])
    summary: dict[str, Any] = {}
    if not only or "mathematics" in only:
        summary["mathematics"] = _run_one_exam(
            exam_key="mathematics",
            fixture_dir=MATH_FIXTURE,
            out_dir=AUDIT_ROOT / "mathematics",
            client=client,
            model_profile=profile,
            baseline_summary=math_baseline,
        )
    if not only or "physics" in only:
        summary["physics"] = _run_one_exam(
            exam_key="physics",
            fixture_dir=PHYSICS_FIXTURE,
            out_dir=AUDIT_ROOT / "physics",
            client=client,
            model_profile=profile,
            baseline_summary=physics_baseline,
        )

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
