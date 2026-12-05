"""Run Mathpix OCR (or text packs), store artifacts, then Bedrock analysis."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.analysis.runner import AnalyzeError, load_syllabus
from app.analysis.runner import run as analyze_run
from app.core.config import OUTPUT_DIR, save_local_output
from app.core.exceptions import MathpixError, S3ConfigError
from app.ocr.mathpix import images_to_pdf
from app.ocr.mathpix import run as ocr_run
from app.services.paper_html import build_paper_html
from app.services.syllabus import normalize_board, resolve_syllabus_path
from app.storage.s3 import (
    IMAGE_SUFFIXES,
    bucket_configured,
    put_json,
    submission_prefix,
    upload_file,
)

StatusCallback = Callable[[str, str], None]

_STAGE_ARTIFACTS = (
    "questions.json",
    "questions.md",
    "answers.json",
    "mapping.json",
    "mapping_candidates.json",
    "mapping_validation.json",
    "multidimensional_validation.json",
    "correction_reconciliation.json",
    "transcription_verification.json",
    "teacher_marks_verification.json",
    "graphical_mcq_selections.json",
    "curriculum_classification.json",
    "reference_solutions.json",
    "reference_validation.json",
    "numerical_verification.json",
    "evaluation_validation.json",
    "learning_profile_validation.json",
    "frontend_analysis_v4_1.json",
    "recovery_history.json",
    "evidence_manifest.json",
    "question_document_normalized.json",
    "answer_document_normalized.json",
    "question_inventory_v4.json",
    "answer_inventory_v4.json",
    "pipeline_metrics.json",
    "evaluation_blocked.json",
    "analysis.json",
    "analysis.md",
    "analysis_debug.json",
)


def local_output_dir_for(job_id: str, manifest: dict[str, Any]) -> Path | None:
    """Return persistent directory under backend/output/ when SAVE_LOCAL_OUTPUT is on."""
    if not save_local_output():
        return None
    raw_name = str(manifest.get("assessment_name") or "").strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._-")[:48]
    short_id = job_id[:8] if len(job_id) >= 8 else job_id
    folder = f"{slug}_{short_id}" if slug else job_id
    run_dir = OUTPUT_DIR / folder
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _persist_source_in_pack(source: Path | None, pack_dir: Path) -> Path | None:
    if source is None or not source.is_file():
        return source
    pack_dir.mkdir(parents=True, exist_ok=True)
    dest = pack_dir / f"source{source.suffix.lower()}"
    if source.resolve() != dest.resolve():
        shutil.copy2(source, dest)
    return dest


def _promote_stage_artifacts(src_dir: Path, run_dir: Path | None) -> None:
    """Copy top-level alignment/evaluation files from answers/ into run_dir root."""
    if run_dir is None or src_dir.resolve() == run_dir.resolve():
        return
    for name in _STAGE_ARTIFACTS:
        candidate = src_dir / name
        if candidate.is_file():
            shutil.copy2(candidate, run_dir / name)


def execute(
    *,
    job_id: str,
    work_dir: Path,
    manifest: dict,
    stored_files: list[str],
    on_status: StatusCallback,
) -> dict:
    """OCR the upload(s), store artifacts in S3, then analyse the script."""
    board = normalize_board(manifest.get("board"))
    manifest["board"] = board
    input_mode = (manifest.get("input_mode") or "combined").strip().lower()
    if input_mode not in {"combined", "separate"}:
        input_mode = "combined"
    manifest["input_mode"] = input_mode

    # Class/chapter are not required; subject is an optional hint. Syllabus falls
    # back to the default catalog when the subject is unknown or open-ended.
    syllabus_path = resolve_syllabus_path(
        board=board,
        subject=manifest.get("subject"),
        class_level=None,
    )
    load_syllabus(syllabus_path)
    if not bucket_configured():
        raise S3ConfigError("Set S3_BUCKET in backend/.env")

    prefix = submission_prefix(job_id)
    run_dir = local_output_dir_for(job_id, manifest)
    manifest_payload = {
        **manifest,
        "syllabus_file": syllabus_path.name,
        "syllabus_board": board,
        **({"local_output_dir": str(run_dir)} if run_dir is not None else {}),
    }
    if run_dir is not None:
        (run_dir / "manifest.json").write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saving local OCR & analysis artifacts to: {run_dir}", flush=True)
    put_json(manifest_payload, f"{prefix}/manifest.json")

    sides = manifest.get("sides") or {}
    if input_mode == "separate":
        question_side = sides.get("questions") or {}
        answer_side = sides.get("answers") or {}
        if not question_side or not answer_side:
            raise MathpixError("Separate mode requires question and answer uploads")

        on_status("ocr", "Reading the question paper")
        question_out = (run_dir / "questions") if run_dir is not None else (work_dir / "ocr" / "questions")
        question_source = _persist_source_in_pack(
            _prepare_side_source(work_dir, question_side), question_out
        )
        _build_pack(question_side, question_source, question_out)
        _upload_ocr(f"{prefix}/questions", question_out, question_source)

        on_status("ocr", "Reading the answer script")
        answer_out = (run_dir / "answers") if run_dir is not None else (work_dir / "ocr" / "answers")
        answer_source = _persist_source_in_pack(
            _prepare_side_source(work_dir, answer_side), answer_out
        )
        _build_pack(answer_side, answer_source, answer_out)
        _upload_ocr(f"{prefix}/answers", answer_out, answer_source)
        # Prefer answer document for the results viewer.
        if answer_source is not None and answer_source.suffix.lower() == ".pdf":
            upload_file(answer_source, f"{prefix}/source.pdf")
        _upload_ocr(prefix, answer_out, answer_source, include_source_pdf=False)

        on_status("analyzing", f"Extracting questions and mapping answers ({board})")
        try:
            analyze_run(
                str(answer_out),
                syllabus_path=syllabus_path,
                source_pdf=answer_source if _is_pdf(answer_source) else None,
                input_mode="separate",
                question_pack_dir=question_out,
                answer_pack_dir=answer_out,
                subject_hint=manifest.get("subject"),
                submission_id=job_id,
                exam_title=manifest.get("assessment_name"),
                on_status=on_status,
            )
        finally:
            _promote_stage_artifacts(answer_out, run_dir)
        on_status("analyzing", "Saving analysis results")
        _upload_analysis(prefix, answer_out)
        report = json.loads((answer_out / "analysis.json").read_text(encoding="utf-8"))
    else:
        side = sides.get("combined") or {
            "input_kind": manifest.get("input_kind"),
            "stored_files": stored_files,
        }
        on_status("ocr", "Reading the paper")
        raw_source = (
            _prepare_side_source(work_dir, side)
            if side.get("stored_files")
            else _legacy_source_pdf(work_dir, manifest, stored_files)
        )
        out_dir = run_dir if run_dir is not None else (work_dir / "ocr")
        source = _persist_source_in_pack(raw_source, out_dir)
        _build_pack(
            side
            if side.get("stored_files")
            else {
                "input_kind": "pdf"
                if _is_pdf(source)
                else ("text" if _is_text(source) else "images"),
                "stored_files": stored_files,
            },
            source,
            out_dir,
        )
        _upload_ocr(prefix, out_dir, source)

        on_status("analyzing", f"Extracting questions and answers ({board})")
        analyze_run(
            str(out_dir),
            syllabus_path=syllabus_path,
            source_pdf=source if _is_pdf(source) else None,
            input_mode="combined",
            question_pack_dir=out_dir,
            answer_pack_dir=out_dir,
            subject_hint=manifest.get("subject"),
            submission_id=job_id,
            exam_title=manifest.get("assessment_name"),
            on_status=on_status,
        )
        on_status("analyzing", "Saving analysis results")
        _upload_analysis(prefix, out_dir)
        report = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))

    if not isinstance(report, dict):
        raise AnalyzeError("analysis.json was not a JSON object")
    return report


def _is_pdf(path: Path | None) -> bool:
    return path is not None and path.is_file() and path.suffix.lower() == ".pdf"


def _is_text(path: Path | None) -> bool:
    return path is not None and path.is_file() and path.suffix.lower() in {".txt", ".md"}


def _prepare_side_source(work_dir: Path, side: dict[str, Any]) -> Path | None:
    """Return a PDF path, text path, or None for image packs already converted."""
    stored = list(side.get("stored_files") or [])
    if not stored:
        raise MathpixError("No uploaded file was saved for this side")
    kind = side.get("input_kind")
    if kind == "images":
        images = [work_dir / relative for relative in stored]
        missing = [path.name for path in images if not path.is_file()]
        if missing:
            raise MathpixError(f"Uploaded images are missing: {', '.join(missing)}")
        role = side.get("role") or "combined"
        dest = work_dir / role / "source.pdf" if role != "combined" else work_dir / "source.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        return images_to_pdf(images, dest)
    path = work_dir / stored[0]
    if not path.is_file():
        raise MathpixError(f"Uploaded file is missing: {path.name}")
    return path


def _legacy_source_pdf(work_dir: Path, manifest: dict, stored_files: list[str]) -> Path:
    if not stored_files:
        raise MathpixError("No uploaded file was saved for this submission")
    source_pdf = work_dir / "source.pdf"
    if manifest.get("input_kind") == "images":
        images = [work_dir / relative for relative in stored_files]
        missing = [path.name for path in images if not path.is_file()]
        if missing:
            raise MathpixError(f"Uploaded images are missing: {', '.join(missing)}")
        return images_to_pdf(images, source_pdf)
    uploaded = work_dir / stored_files[0]
    if not uploaded.is_file():
        raise MathpixError(f"Uploaded PDF is missing: {uploaded.name}")
    if uploaded.resolve() != source_pdf.resolve():
        source_pdf.write_bytes(uploaded.read_bytes())
    return source_pdf


def _build_pack(side: dict[str, Any], source: Path | None, out_dir: Path) -> None:
    """OCR a PDF/image pack or synthesize a text pack under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = side.get("input_kind")
    if kind == "text" or (source is not None and _is_text(source)):
        if source is None or not source.is_file():
            raise MathpixError("Text source is missing")
        write_text_pack(source.read_text(encoding="utf-8"), out_dir)
        return
    if source is None or not _is_pdf(source):
        raise MathpixError("PDF source is missing for OCR")
    # Reuse valid existing Mathpix OCR artifacts when already present (idempotent retry / cost savings).
    mmd_dir = out_dir / "mmd"
    if (out_dir / "lines.json").is_file() and mmd_dir.is_dir() and list(mmd_dir.rglob("*.mmd")):
        return
    ocr_run(pdf_path=source, out_dir=out_dir)


def write_text_pack(text: str, out_dir: Path) -> None:
    """Create a synthetic Mathpix-like pack from plain text."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mmd_dir = out_dir / "mmd"
    mmd_dir.mkdir(parents=True, exist_ok=True)
    (mmd_dir / "images").mkdir(parents=True, exist_ok=True)
    content = text.strip() + ("\n" if text and not text.endswith("\n") else "")
    (mmd_dir / "document.mmd").write_text(content, encoding="utf-8")
    lines = []
    for index, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        lines.append(
            {
                "id": f"p1-l{index}",
                "type": "text",
                "subtype": None,
                "is_handwritten": False,
                "is_printed": True,
                "confidence": 1.0,
                "text": line,
                "text_display": line,
                "region": None,
            }
        )
    payload = {
        "pages": [
            {
                "page": 1,
                "page_width": 800,
                "page_height": max(1000, 24 * max(len(lines), 1)),
                "page_confidence": 1.0,
                "lines": lines,
            }
        ]
    }
    (out_dir / "lines.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _upload_ocr(
    prefix: str,
    out_dir: Path,
    source: Path | None,
    *,
    include_source_pdf: bool = True,
) -> None:
    lines_path = out_dir / "lines.json"
    mmd_dir = out_dir / "mmd"
    if not lines_path.is_file():
        raise MathpixError(f"Missing lines.json in {out_dir}")
    if not mmd_dir.is_dir():
        raise MathpixError(f"Missing mmd/ in {out_dir}")

    if include_source_pdf and source is not None and _is_pdf(source):
        upload_file(source, f"{prefix}/source.pdf")
    upload_file(lines_path, f"{prefix}/lines.json")
    mmd_count = 0
    for path in sorted(mmd_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            upload_file(path, f"{prefix}/images/{path.name}")
            continue
        relative = path.relative_to(mmd_dir).as_posix()
        upload_file(path, f"{prefix}/mmd/{relative}")
        if path.suffix.lower() == ".mmd":
            mmd_count += 1
    if mmd_count == 0:
        raise MathpixError(f"No .mmd file found under {mmd_dir}")

    mmd_files = sorted(mmd_dir.rglob("*.mmd"))
    if mmd_files:
        job_id = prefix.rstrip("/").split("/")[-1]
        # Nested prefixes end with questions/answers — use parent job id for URLs.
        if job_id in {"questions", "answers"}:
            job_id = prefix.rstrip("/").split("/")[-2]
        mmd_text = mmd_files[0].read_text(encoding="utf-8")
        paper = build_paper_html(
            mmd_text,
            image_url=lambda name: f"/api/v1/submissions/{job_id}/files/images/{name}",
            title="Student paper (Mathpix OCR)",
        )
        paper_path = out_dir / "paper.html"
        paper_path.write_text(paper, encoding="utf-8")
        upload_file(paper_path, f"{prefix}/paper.html")


def _upload_analysis(prefix: str, out_dir: Path) -> None:
    for name in (
        "analysis.json",
        "analysis.md",
        "questions.md",
        "questions.json",
        "answers.json",
        "mapping.json",
        "mapping_candidates.json",
        "mapping_validation.json",
        "multidimensional_validation.json",
        "correction_reconciliation.json",
        "transcription_verification.json",
        "teacher_marks_verification.json",
        "graphical_mcq_selections.json",
        "curriculum_classification.json",
        "reference_solutions.json",
        "reference_validation.json",
        "numerical_verification.json",
        "evaluation_validation.json",
        "learning_profile_validation.json",
        "frontend_analysis_v4_1.json",
        "recovery_history.json",
        "evidence_manifest.json",
        "pipeline_metrics.json",
        "evaluation_blocked.json",
    ):
        path = out_dir / name
        if not path.is_file():
            if name in {"analysis.json", "analysis.md"}:
                raise AnalyzeError(f"Analysis did not write {name}")
            continue
        upload_file(path, f"{prefix}/{name}")
    # Upload controlled document-viewer page renders & scoped answer crops
    for subdir in ("page_renders", "question_page_renders", "answer_crops"):
        d = out_dir / subdir
        if not d.is_dir():
            continue
        for asset in sorted(d.iterdir()):
            if asset.is_file() and asset.suffix.lower() in IMAGE_SUFFIXES:
                upload_file(asset, f"{prefix}/{subdir}/{asset.name}")
