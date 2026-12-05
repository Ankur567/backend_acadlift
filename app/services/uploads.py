"""Validate PDF, page photos, or text and spool them to a work directory."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from app.core.exceptions import UploadRejected

MAX_BYTES = 25 * 1024 * 1024
MAX_IMAGES = 40
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_TEXT_SUFFIXES = {".txt", ".md"}
INPUT_MODES = frozenset({"combined", "separate"})


def _detect(suffix: str, header: bytes) -> str | None:
    if suffix == ".pdf" and header.startswith(b"%PDF"):
        return "pdf"
    if suffix in {".jpg", ".jpeg"} and header.startswith(b"\xff\xd8\xff"):
        return "image"
    if suffix == ".png" and header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image"
    if (
        suffix == ".webp"
        and len(header) >= 12
        and header.startswith(b"RIFF")
        and header[8:12] == b"WEBP"
    ):
        return "image"
    if suffix in _TEXT_SUFFIXES:
        return "text"
    return None


def normalize_input_mode(value: str | None) -> str:
    mode = (value or "combined").strip().lower()
    if mode not in INPUT_MODES:
        raise UploadRejected("input_mode must be 'combined' or 'separate'")
    return mode


async def accept_uploads(
    *,
    input_mode: str,
    files: list[UploadFile] | None = None,
    question_files: list[UploadFile] | None = None,
    answer_files: list[UploadFile] | None = None,
) -> tuple[Path, dict, list[str]]:
    """Save uploads by input mode. Returns work dir, manifest, and flat stored paths."""
    mode = normalize_input_mode(input_mode)
    files = list(files or [])
    question_files = list(question_files or [])
    answer_files = list(answer_files or [])

    work_dir = Path(tempfile.mkdtemp(prefix="acadlift-"))
    try:
        if mode == "combined":
            if not files:
                raise UploadRejected("Choose a PDF, page images, or a text file")
            if question_files or answer_files:
                raise UploadRejected(
                    "Combined mode uses files only; leave question_files and answer_files empty"
                )
            side = await _accept_side(work_dir, files, role="")
            manifest: dict[str, Any] = {
                "input_mode": mode,
                "input_kind": side["input_kind"],
                "original_filenames": side["original_filenames"],
                "sides": {"combined": side},
            }
            return work_dir, manifest, list(side["stored_files"])

        if files:
            raise UploadRejected(
                "Separate mode uses question_files and answer_files; leave files empty"
            )
        if not question_files:
            raise UploadRejected("Upload a question paper")
        if not answer_files:
            raise UploadRejected("Upload an answer script")

        question_side = await _accept_side(work_dir, question_files, role="questions")
        answer_side = await _accept_side(work_dir, answer_files, role="answers")
        stored = list(question_side["stored_files"]) + list(answer_side["stored_files"])
        manifest = {
            "input_mode": mode,
            "input_kind": "separate",
            "original_filenames": {
                "questions": question_side["original_filenames"],
                "answers": answer_side["original_filenames"],
            },
            "sides": {
                "questions": question_side,
                "answers": answer_side,
            },
        }
        return work_dir, manifest, stored
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise


async def _accept_side(
    work_dir: Path, files: list[UploadFile], *, role: str
) -> dict[str, Any]:
    """Save one PDF, ordered images, or one text file under an optional role prefix."""
    if not files:
        raise UploadRejected("Choose a PDF, page images, or a text file")

    incoming = work_dir / "incoming" / (role or "combined")
    incoming.mkdir(parents=True, exist_ok=True)
    saved: list[tuple[str, str, Path]] = []
    for index, upload in enumerate(files, start=1):
        original = Path(upload.filename or "").name
        suffix = Path(original).suffix.lower()
        if (
            suffix != ".pdf"
            and suffix not in _IMAGE_SUFFIXES
            and suffix not in _TEXT_SUFFIXES
        ):
            raise UploadRejected(
                "Upload one PDF, page images as JPEG/PNG/WEBP, or one TXT/MD file"
            )
        dest = incoming / f"{index:03d}{suffix}"
        size = await _spool(upload, dest, original or dest.name)
        if size == 0:
            raise UploadRejected(f"{original or 'file'} is empty")
        kind = _detect(suffix, dest.read_bytes()[:16])
        if kind is None:
            raise UploadRejected(
                f"{original or 'file'} is not a PDF, JPEG, PNG, WEBP, TXT, or MD"
            )
        if kind == "text":
            try:
                dest.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise UploadRejected(
                    f"{original or 'file'} must be UTF-8 text"
                ) from exc
        saved.append((kind, original or dest.name, dest))

    kinds = {item[0] for item in saved}
    if len(kinds) > 1:
        raise UploadRejected(
            "Upload either one PDF, page images, or one text file — not mixed"
        )
    pdfs = [item for item in saved if item[0] == "pdf"]
    images = [item for item in saved if item[0] == "image"]
    texts = [item for item in saved if item[0] == "text"]
    if len(pdfs) > 1:
        raise UploadRejected("Upload one PDF at a time")
    if len(texts) > 1:
        raise UploadRejected("Upload one text file at a time")
    if len(images) > MAX_IMAGES:
        raise UploadRejected(f"Upload at most {MAX_IMAGES} page images")

    root = work_dir / role if role else work_dir
    root.mkdir(parents=True, exist_ok=True)

    if pdfs:
        target = root / "source.pdf"
        shutil.move(pdfs[0][2], target)
        stored = [target.relative_to(work_dir).as_posix()]
        input_kind = "pdf"
        originals = [pdfs[0][1]]
    elif texts:
        source = texts[0][2]
        suffix = source.suffix.lower() or ".txt"
        target = root / f"source{suffix}"
        shutil.move(source, target)
        stored = [target.relative_to(work_dir).as_posix()]
        input_kind = "text"
        originals = [texts[0][1]]
    else:
        upload_dir = root / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        stored = []
        originals = []
        for index, item in enumerate(images, start=1):
            source = item[2]
            dest = upload_dir / f"{index:03d}{source.suffix.lower()}"
            shutil.move(source, dest)
            stored.append(dest.relative_to(work_dir).as_posix())
            originals.append(item[1])
        input_kind = "images"

    shutil.rmtree(incoming, ignore_errors=True)
    return {
        "role": role or "combined",
        "input_kind": input_kind,
        "original_filenames": originals,
        "stored_files": stored,
    }


async def _spool(upload: UploadFile, dest: Path, label: str) -> int:
    size = 0
    try:
        with dest.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_BYTES:
                    raise UploadRejected(f"{label} is larger than 25 MB")
                handle.write(chunk)
    finally:
        await upload.close()
    return size
