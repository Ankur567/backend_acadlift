"""Stage B0 Curriculum-grounded hierarchical topic classifier (Section 12).

Classifies every assessable QuestionUnit independently of student performance
against a versioned curriculum taxonomy:
  Board -> Class -> Subject -> Chapter -> Topic -> Subtopic -> Learning Objective.

For unsupported boards/subjects, emits an explicit provisional classification
(`classification_status="provisional_unmapped"`) rather than inventing fake
official curriculum IDs.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.analysis.schemas_v4 import QuestionInventoryV4, QuestionUnit
from app.analysis.schemas_v4_1 import CurriculumClassification
from app.core.config import BACKEND_ROOT

DEFAULT_TAXONOMY_PATH = BACKEND_ROOT / "data" / "syllabus" / "icse_class10_physics_taxonomy_v1.json"


@lru_cache(maxsize=8)
def load_taxonomy(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_TAXONOMY_PATH
    if not target.is_file():
        return {"taxonomy_version": "unavailable", "entries": []}
    return json.loads(target.read_text(encoding="utf-8"))


def valid_taxonomy_ids(taxonomy: dict[str, Any] | None = None) -> set[str]:
    tax = taxonomy or load_taxonomy()
    return {
        str(e.get("curriculum_topic_id") or "").strip()
        for e in (tax.get("entries") or [])
        if e.get("curriculum_topic_id")
    }


def _question_full_text(unit: QuestionUnit) -> str:
    parts = [
        unit.shared_context or "",
        unit.question_text_verified or unit.question_text_raw or "",
        " ".join((o.text_verified or o.text_raw or "") for o in unit.options),
    ]
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


def _phrase_matches(text_lower: str, phrase: str) -> bool:
    p = phrase.strip().lower()
    if not p:
        return False
    # Use word boundaries for alphanumeric phrases so short words don't falsely match substrings
    escaped = re.escape(p)
    if p[0].isalnum() and p[-1].isalnum():
        return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text_lower))
    return p in text_lower


def classify_question_unit(
    unit: QuestionUnit,
    *,
    taxonomy: dict[str, Any] | None = None,
    subject_guess: str | None = None,
    board_hint: str | None = None,
    class_level: str | int | None = None,
) -> CurriculumClassification:
    """Classify ONE QuestionUnit strictly from its question text/options (zero student input)."""
    tax = taxonomy or load_taxonomy()
    tax_version = str(tax.get("taxonomy_version") or "unknown")
    tax_board = str(tax.get("board") or board_hint or "").strip()
    tax_class = str(tax.get("class_level") or (f"Class {class_level}" if class_level else "")).strip()
    tax_subject = str(tax.get("subject") or subject_guess or "").strip()

    # Check if the examination subject clearly belongs to a different discipline than the loaded taxonomy
    if (
        subject_guess
        and tax.get("subject")
        and subject_guess.strip().lower() != str(tax.get("subject")).strip().lower()
        and str(tax.get("subject")).strip().lower() not in subject_guess.strip().lower()
    ):
        return CurriculumClassification(
            question_id=unit.canonical_question_id,
            board=str(board_hint or ""),
            class_level=str(class_level or ""),
            subject=subject_guess.strip(),
            chapter=unit.topics[0] if unit.topics else subject_guess.strip(),
            topic=unit.topics[0] if unit.topics else "General",
            subtopic="Unmapped curriculum subtopic",
            learning_objective="Curriculum taxonomy not configured for this subject.",
            curriculum_topic_id=f"provisional.{re.sub(r'[^a-z0-9]+', '_', subject_guess.lower()).strip('_')}.general",
            supporting_concepts=[],
            classification_evidence=[f"Loaded taxonomy is for {tax.get('subject')}; paper subject is {subject_guess}."],
            taxonomy_version=tax_version,
            classification_status="provisional_unmapped",
            uncertainty_reason=f"No official taxonomy loaded for subject '{subject_guess}'.",
        )

    full_text = _question_full_text(unit)
    stem_only = re.sub(r"\s+", " ", (unit.question_text_verified or unit.question_text_raw or "")).strip().lower()
    shared_only = re.sub(r"\s+", " ", (unit.shared_context or "")).strip().lower()
    full_lower = full_text.lower()

    best_entry: dict[str, Any] | None = None
    best_score = 0.0
    best_evidence: list[str] = []
    runner_up_score = 0.0

    for entry in tax.get("entries") or []:
        score = 0.0
        matched: list[str] = []

        for sp in entry.get("strong_phrases") or []:
            if _phrase_matches(stem_only, sp):
                score += 6.0
                matched.append(f"strong_stem:'{sp}'")
            elif _phrase_matches(full_lower, sp):
                score += 4.5
                matched.append(f"strong_context:'{sp}'")

        for kw in entry.get("keywords") or []:
            if _phrase_matches(stem_only, kw):
                score += 2.5
                matched.append(f"stem:'{kw}'")
            elif _phrase_matches(shared_only, kw):
                score += 1.2
                matched.append(f"shared:'{kw}'")
            elif _phrase_matches(full_lower, kw):
                score += 1.0
                matched.append(f"option:'{kw}'")

        if score > best_score:
            runner_up_score = best_score
            best_score = score
            best_entry = entry
            best_evidence = matched
        elif score > runner_up_score:
            runner_up_score = score

    if best_entry is not None and best_score >= 2.5:
        status = "taxonomy_matched"
        uncertainty = ""
        if runner_up_score > 0 and (best_score - runner_up_score) < 1.0 and best_score < 5.0:
            status = "uncertain"
            uncertainty = f"Close taxonomy score between multiple subtopics (top={best_score:.1f}, runner_up={runner_up_score:.1f})."
        return CurriculumClassification(
            question_id=unit.canonical_question_id,
            board=tax_board,
            class_level=tax_class,
            subject=tax_subject,
            chapter=str(best_entry.get("chapter") or ""),
            topic=str(best_entry.get("topic") or ""),
            subtopic=str(best_entry.get("subtopic") or ""),
            learning_objective=str(best_entry.get("learning_objective") or ""),
            curriculum_topic_id=str(best_entry.get("curriculum_topic_id") or ""),
            supporting_concepts=list(best_entry.get("supporting_concepts") or []),
            classification_evidence=best_evidence[:6],
            taxonomy_version=tax_version,
            classification_status=status,  # type: ignore[arg-type]
            uncertainty_reason=uncertainty,
        )

    # Fallback: provisional unmapped (never invent unrelated topics!)
    fallback_chapter = unit.topics[0] if unit.topics else (tax_subject or "General")
    return CurriculumClassification(
        question_id=unit.canonical_question_id,
        board=tax_board,
        class_level=tax_class,
        subject=tax_subject,
        chapter=fallback_chapter,
        topic=fallback_chapter,
        subtopic="General",
        learning_objective="Learning objective requires manual curriculum mapping.",
        curriculum_topic_id=f"provisional.{re.sub(r'[^a-z0-9]+', '_', fallback_chapter.lower()).strip('_') or 'general'}",
        supporting_concepts=[],
        classification_evidence=["No strong keyword match in loaded taxonomy."],
        taxonomy_version=tax_version,
        classification_status="provisional_unmapped",
        uncertainty_reason="Question wording did not strongly match a controlled subtopic in the loaded taxonomy.",
    )


def classify_question_inventory(
    inventory: QuestionInventoryV4,
    *,
    taxonomy_path: Path | None = None,
    board_hint: str | None = None,
) -> dict[str, CurriculumClassification]:
    """Classify every assessable unit in a QuestionInventoryV4 and update unit.topics cleanly."""
    tax = load_taxonomy(taxonomy_path)
    results: dict[str, CurriculumClassification] = {}
    for unit in inventory.assessable_units:
        cls = classify_question_unit(
            unit,
            taxonomy=tax,
            subject_guess=inventory.subject_guess,
            board_hint=board_hint,
            class_level=inventory.class_level,
        )
        results[unit.canonical_question_id] = cls
        # Replace noisy broad keyword tags with clean hierarchical chapter/subtopic
        if cls.classification_status == "taxonomy_matched":
            unit.topics = list(dict.fromkeys([t for t in [cls.chapter, cls.subtopic] if t]))
    return results
