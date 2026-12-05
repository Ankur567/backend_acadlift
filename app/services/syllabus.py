"""Resolve board + subject to a local syllabus JSON path."""

from __future__ import annotations

from pathlib import Path

from app.core.config import DEFAULT_SYLLABUS, SYLLABUS_DIR
from app.core.exceptions import AnalyzeError

SUPPORTED_BOARDS = ("ICSE", "CBSE")

# class_level → subject → board → filename under data/syllabus/
_SYLLABUS_FILES: dict[str, dict[str, dict[str, str]]] = {
    "10": {
        "physics": {
            "ICSE": "icse_class10_physics.json",
            "CBSE": "cbse_class10_physics.json",
        }
    }
}


def normalize_board(board: str | None) -> str:
    """Accept ICSE / CBSE (case-insensitive). Default ICSE for Physics papers."""
    if board is None or not str(board).strip():
        return "ICSE"
    key = str(board).strip().upper()
    # Common typos / spaced variants from forms.
    aliases = {
        "I CSE": "ICSE",
        "I.C.S.E": "ICSE",
        "I.C.S.E.": "ICSE",
        "C.B.S.E": "CBSE",
        "C.B.S.E.": "CBSE",
    }
    key = aliases.get(key, key.replace(" ", ""))
    if key not in SUPPORTED_BOARDS:
        raise AnalyzeError(
            f"Unsupported board {board!r}. Choose one of: {', '.join(SUPPORTED_BOARDS)}"
        )
    return key


def resolve_syllabus_path(
    *,
    board: str | None = None,
    subject: str | None = None,
    class_level: str | None = None,
) -> Path:
    """Pick the syllabus file for this submission. Falls back to DEFAULT_SYLLABUS."""
    resolved_board = normalize_board(board)
    subject_key = (subject or "Physics").strip().lower() or "physics"
    class_key = _class_key(class_level)

    by_subject = _SYLLABUS_FILES.get(class_key) or {}
    by_board = by_subject.get(subject_key)
    if by_board is None:
        # Only Class 10 Physics is catalogued so far; keep CLI default for others.
        path = DEFAULT_SYLLABUS
    else:
        filename = by_board.get(resolved_board)
        if not filename:
            raise AnalyzeError(
                f"No syllabus for board={resolved_board}, "
                f"class={class_key}, subject={subject_key}"
            )
        path = SYLLABUS_DIR / filename

    if not path.is_file():
        raise AnalyzeError(f"Syllabus not found: {path}")
    return path


def _class_key(class_level: str | None) -> str:
    if not class_level:
        return "10"
    text = str(class_level).strip().lower()
    for token in text.replace("-", " ").split():
        if token.isdigit():
            return token
        digits = "".join(ch for ch in token if ch.isdigit())
        if digits:
            return digits
    return "10"
