"""Unit tests for persisting question & answer OCR packs under backend/output/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from app.services import pipeline


def test_separate_mode_persists_question_and_answer_ocr_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_output_root = tmp_path / "backend_output"
    work_dir = tmp_path / "work"
    (work_dir / "questions").mkdir(parents=True)
    (work_dir / "answers").mkdir(parents=True)
    (work_dir / "questions" / "source.txt").write_text("Q1. Define force.\n", encoding="utf-8")
    (work_dir / "answers" / "source.txt").write_text("Ans 1: Push or pull.\n", encoding="utf-8")

    monkeypatch.setattr(pipeline, "OUTPUT_DIR", fake_output_root)
    monkeypatch.setattr(pipeline, "save_local_output", lambda: True)
    monkeypatch.setattr(pipeline, "bucket_configured", lambda: True)
    monkeypatch.setattr(pipeline, "put_json", lambda payload, key: None)
    monkeypatch.setattr(pipeline, "upload_file", lambda local, key: None)

    def _fake_analyze_run(
        folder_name: str,
        *,
        question_pack_dir: Path | None = None,
        answer_pack_dir: Path | None = None,
        **_kwargs: Any,
    ) -> Path:
        assert question_pack_dir is not None and (question_pack_dir / "lines.json").is_file()
        assert answer_pack_dir is not None and (answer_pack_dir / "lines.json").is_file()
        out = Path(folder_name)
        (out / "questions.json").write_text('{"questions": [{"number": "1"}]}\n', encoding="utf-8")
        (out / "answers.json").write_text('{"answers": [{"number_guess": "1"}]}\n', encoding="utf-8")
        (out / "mapping.json").write_text('{"meta": {"strategy": "direct"}}\n', encoding="utf-8")
        (out / "analysis.json").write_text('{"summary": "Good", "questions": []}\n', encoding="utf-8")
        (out / "analysis.md").write_text("# Analysis\n", encoding="utf-8")
        return out

    monkeypatch.setattr(pipeline, "analyze_run", _fake_analyze_run)

    manifest = {
        "assessment_name": "Class 10 Physics Test",
        "board": "ICSE",
        "input_mode": "separate",
        "sides": {
            "questions": {
                "role": "questions",
                "input_kind": "text",
                "stored_files": ["questions/source.txt"],
            },
            "answers": {
                "role": "answers",
                "input_kind": "text",
                "stored_files": ["answers/source.txt"],
            },
        },
    }

    job_id = "feb8fe8f5bdf42eeb426e2134f5cbdc6"
    report = pipeline.execute(
        job_id=job_id,
        work_dir=work_dir,
        manifest=manifest,
        stored_files=["questions/source.txt", "answers/source.txt"],
        on_status=lambda _phase, _msg: None,
    )
    # Simulate worker cleanup of temporary work_dir.
    shutil.rmtree(work_dir)

    assert report["summary"] == "Good"
    run_dir = fake_output_root / "Class_10_Physics_Test_feb8fe8f"
    assert run_dir.is_dir()

    # Question OCR pack preserved side-by-side with Answer OCR pack.
    assert (run_dir / "questions" / "source.txt").is_file()
    assert (run_dir / "questions" / "lines.json").is_file()
    assert (run_dir / "questions" / "mmd" / "document.mmd").is_file()
    assert (run_dir / "questions" / "paper.html").is_file()

    assert (run_dir / "answers" / "source.txt").is_file()
    assert (run_dir / "answers" / "lines.json").is_file()
    assert (run_dir / "answers" / "mmd" / "document.mmd").is_file()
    assert (run_dir / "answers" / "paper.html").is_file()

    # Alignment & evaluation artifacts promoted to run_dir root for easy inspection.
    assert json.loads((run_dir / "questions.json").read_text())["questions"][0]["number"] == "1"
    assert json.loads((run_dir / "answers.json").read_text())["answers"][0]["number_guess"] == "1"
    assert (run_dir / "mapping.json").is_file()
    assert (run_dir / "analysis.json").is_file()
    assert (run_dir / "manifest.json").is_file()
