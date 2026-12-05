"""Bounded targeted recovery and self-healing for Stage A4 validation failures.

Addresses specific validation errors and recoverable visual warnings without
full-document reprocessing:
- Missing/truncated MCQ options or image-only question IDs -> targeted visual verification
  on the affected question page(s) only.
- Unresolved/missing image crops -> local crop recovery from rendered original PDF page
  images using Mathpix bounding boxes (zero external URL fetches).
- Low-confidence/truncated/crossed-out/unmapped answers -> targeted visual verification on
  the affected answer page(s) only, followed by re-mapping.
- Structural mapping errors -> rebuild mapping from verified inventories.

Hard safety guarantees:
- Configurable max_recovery_attempts (default 2) and wall-clock deadline.
- Never fabricates missing content to force validation to pass.
- Preserves previous versions and emits an explicit recovery_history audit trail.
- Escalates unrecoverable critical errors cleanly to manual_review_required.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.analysis.answer_extractor import apply_answer_visual_verification
from app.analysis.mapper import map_answers_to_questions
from app.analysis.question_extractor import apply_question_visual_verification
from app.analysis.schemas_v4 import (
    AnswerInventoryV4,
    MappingResultV4,
    MappingValidationReport,
    NormalizedDocument,
    QuestionInventoryV4,
    RecoveryAction,
)
from app.analysis.validator import validate_mapping
from app.analysis.visual_verifier import VisualVerifier, crop_region_from_page


@dataclass
class RecoveryConfig:
    max_attempts: int = 2
    deadline_seconds: float = 180.0
    recover_warnings: bool = True


@dataclass
class RecoveryOutcome:
    question_inventory: QuestionInventoryV4
    answer_inventory: AnswerInventoryV4
    mapping: MappingResultV4
    validation: MappingValidationReport
    recovery_history: list[dict[str, Any]] = field(default_factory=list)
    recovery_required: bool = False


def _recover_missing_crops(
    doc: NormalizedDocument,
    images_by_name: dict[str, Path],
    page_renders: dict[int, Path],
    dest_dir: Path,
) -> list[str]:
    """Recover missing image crops locally from original page renders using verified bboxes."""
    recovered: list[str] = []
    dims_by_page = {pd.page_number: pd for pd in doc.page_dimensions}
    for asset in doc.image_assets:
        name = Path(asset.storage_reference).name
        if name in images_by_name and images_by_name[name].is_file():
            continue
        if asset.bounding_box is None or asset.page_number is None:
            continue
        page_img = page_renders.get(asset.page_number)
        if page_img is None or not page_img.is_file():
            continue
        out_path = dest_dir / f"recovered_{name}"
        saved = crop_region_from_page(
            page_img,
            asset.bounding_box,
            dims_by_page.get(asset.page_number),
            out_path,
        )
        if saved is not None:
            images_by_name[name] = saved
            asset.storage_reference = str(saved)
            asset.resolution_status = "recovered_from_page"
            asset.notes.append(f"Recovered crop from page {asset.page_number} render.")
            recovered.append(name)
    return recovered


def run_bounded_recovery(
    *,
    question_doc: NormalizedDocument,
    answer_doc: NormalizedDocument,
    question_inventory: QuestionInventoryV4,
    answer_inventory: AnswerInventoryV4,
    mapping: MappingResultV4,
    initial_validation: MappingValidationReport,
    input_mode: str = "separate",
    verifier: VisualVerifier | None = None,
    question_page_renders: dict[int, Path] | None = None,
    answer_page_renders: dict[int, Path] | None = None,
    question_images_by_name: dict[str, Path] | None = None,
    answer_images_by_name: dict[str, Path] | None = None,
    recovered_crops_dir: Path | None = None,
    config: RecoveryConfig | None = None,
) -> RecoveryOutcome:
    """Execute bounded, targeted recovery actions until validation stabilizes or budget ends."""
    cfg = config or RecoveryConfig()
    q_inv = question_inventory
    a_inv = answer_inventory
    cur_map = mapping
    cur_val = initial_validation
    q_imgs = dict(question_images_by_name or {})
    a_imgs = dict(answer_images_by_name or {})
    q_pages = question_page_renders or {}
    a_pages = answer_page_renders or {}
    crops_dir = recovered_crops_dir or Path("/tmp/acadlift_recovered_crops")

    all_actions: list[RecoveryAction] = []
    history: list[dict[str, Any]] = []
    started = time.monotonic()

    recoverable_warning_codes = {
        "INCOMPLETE_MCQ_OPTIONS",
        "QUESTION_REQUIRES_VISUAL_VERIFICATION",
        "ANSWER_REQUIRES_VISUAL_VERIFICATION",
        "MISSING_QUESTION_IMAGE_ASSET",
        "MISSING_ANSWER_IMAGE_ASSET",
        "UNRESOLVED_ANSWER_BLOCKS",
    }

    def _needs_recovery(val: MappingValidationReport) -> bool:
        if val.errors:
            return True
        if cfg.recover_warnings and any(w.code in recoverable_warning_codes for w in val.warnings):
            return True
        return False

    if not _needs_recovery(cur_val):
        history.append(
            {
                "attempt": 0,
                "status": "no_recovery_required",
                "validation_status": cur_val.validation_status,
                "reason": "Initial Stage A4 validation passed without recoverable errors or warnings.",
            }
        )
        return RecoveryOutcome(
            question_inventory=q_inv,
            answer_inventory=a_inv,
            mapping=cur_map,
            validation=cur_val,
            recovery_history=history,
            recovery_required=False,
        )

    for attempt in range(1, cfg.max_attempts + 1):
        if time.monotonic() - started > cfg.deadline_seconds:
            action = RecoveryAction(
                action_id=f"rec_{len(all_actions) + 1:03d}",
                action_type="deadline_exceeded",
                reason=f"Recovery deadline ({cfg.deadline_seconds}s) exceeded before attempt {attempt}.",
                attempt=attempt,
                status="skipped_budget",
            )
            all_actions.append(action)
            history.append({"attempt": attempt, "status": "deadline_exceeded", "action": action.model_dump()})
            break

        issues = list(cur_val.errors) + (list(cur_val.warnings) if cfg.recover_warnings else [])
        made_change = False
        attempt_actions: list[RecoveryAction] = []

        # 1. Recover missing image crops locally from rendered PDF pages
        crop_codes = {"MISSING_QUESTION_IMAGE_ASSET", "MISSING_ANSWER_IMAGE_ASSET", "DIAGRAM_ONLY_WITHOUT_IMAGE"}
        if any(i.code in crop_codes for i in issues):
            rec_q = _recover_missing_crops(question_doc, q_imgs, q_pages, crops_dir / "questions")
            rec_a = _recover_missing_crops(answer_doc, a_imgs, a_pages, crops_dir / "answers")
            if rec_q or rec_a:
                made_change = True
            act = RecoveryAction(
                action_id=f"rec_{len(all_actions) + len(attempt_actions) + 1:03d}",
                action_type="recover_missing_image_crops",
                reason="Missing image assets detected by Stage A4.",
                attempt=attempt,
                status="applied" if (rec_q or rec_a) else "no_change",
                outcome_summary=f"Recovered {len(rec_q)} question crop(s) and {len(rec_a)} answer crop(s).",
            )
            attempt_actions.append(act)

        # 2. Targeted visual verification for affected question units (e.g. missing MCQ options / image IDs)
        q_vis_targets = sorted(
            {
                qid
                for i in issues
                if i.code in {"INCOMPLETE_MCQ_OPTIONS", "QUESTION_REQUIRES_VISUAL_VERIFICATION"}
                for qid in i.affected_question_ids
            }
        )
        if q_vis_targets and verifier is not None and verifier.enabled and q_pages:
            q_inv_next = q_inv.model_copy(deep=True)
            q_inv_next.version = q_inv.version + 1
            notes = apply_question_visual_verification(
                q_inv_next,
                verifier=verifier,
                page_renders=q_pages,
                images_by_name=q_imgs,
                target_question_ids=set(q_vis_targets),
            )
            changed = q_inv_next.immutable_hash != q_inv.immutable_hash
            if changed:
                q_inv = q_inv_next
                made_change = True
            act = RecoveryAction(
                action_id=f"rec_{len(all_actions) + len(attempt_actions) + 1:03d}",
                action_type="visual_verify_questions",
                target_question_id=",".join(q_vis_targets),
                reason=f"Targeted visual recovery for question(s): {', '.join(q_vis_targets)}.",
                attempt=attempt,
                status="applied" if changed else "no_change",
                outcome_summary="; ".join(notes) or "No visual changes produced.",
            )
            attempt_actions.append(act)

        # 3. Targeted visual verification for affected answer blocks
        a_vis_targets = sorted(
            {
                aid
                for i in issues
                if i.code in {"ANSWER_REQUIRES_VISUAL_VERIFICATION", "ANSWERED_WITHOUT_EVIDENCE", "UNRESOLVED_ANSWER_BLOCKS"}
                for aid in i.affected_answer_ids
            }
        )
        if a_vis_targets and verifier is not None and verifier.enabled and a_pages:
            a_inv_next = a_inv.model_copy(deep=True)
            a_inv_next.version = a_inv.version + 1
            for ans in a_inv_next.answers:
                if ans.answer_id in a_vis_targets:
                    ans.requires_visual_verification = True
            notes = apply_answer_visual_verification(
                a_inv_next,
                verifier=verifier,
                page_renders=a_pages,
                images_by_name=a_imgs,
                target_answer_ids=set(a_vis_targets),
            )
            changed = any(
                a.visual_verification_used and a.answer_id in a_vis_targets
                for a in a_inv_next.answers
            )
            if changed:
                a_inv = a_inv_next
                made_change = True
            act = RecoveryAction(
                action_id=f"rec_{len(all_actions) + len(attempt_actions) + 1:03d}",
                action_type="visual_verify_answers",
                target_answer_id=",".join(a_vis_targets),
                reason=f"Targeted visual verification for answer(s): {', '.join(a_vis_targets)}.",
                attempt=attempt,
                status="applied" if changed else "no_change",
                outcome_summary="; ".join(notes) or "No visual changes produced.",
            )
            attempt_actions.append(act)

        # 4. Rebuild mapping when inventories changed OR structural mapping errors existed
        structural_err_codes = {
            "MISSING_QUESTION_COVERAGE",
            "UNAUTHORIZED_QUESTION_ID",
            "MAPPING_INVENTORY_HASH_MISMATCH",
            "IDENTIFIER_OR_TEXT_MODIFIED",
            "LOST_ANSWER_BLOCKS",
            "DUPLICATE_QUESTION_ID",
            "UNINTENDED_ANSWER_REUSE",
            "QUESTION_VERSION_MISMATCH",
            "ANSWER_VERSION_MISMATCH",
            "NOT_ANSWERED_HAS_LINKED_ANSWERS",
        }
        has_structural_err = any(e.code in structural_err_codes for e in cur_val.errors)
        if made_change or has_structural_err:
            cur_map = map_answers_to_questions(
                q_inv,
                a_inv,
                input_mode=input_mode,
                verifier=verifier,
                answer_page_renders=a_pages,
                mapping_version=cur_map.mapping_version + 1,
            )
            made_change = True
            act = RecoveryAction(
                action_id=f"rec_{len(all_actions) + len(attempt_actions) + 1:03d}",
                action_type="rebuild_mapping",
                reason="Regenerated versioned mapping after inventory/structural recovery.",
                attempt=attempt,
                status="applied",
                outcome_summary=f"Produced mapping_version={cur_map.mapping_version}.",
            )
            attempt_actions.append(act)

        all_actions.extend(attempt_actions)
        cur_val = validate_mapping(
            q_inv,
            a_inv,
            cur_map,
            question_images_by_name=q_imgs,
            answer_images_by_name=a_imgs,
            recovery_actions=all_actions,
        )
        history.append(
            {
                "attempt": attempt,
                "actions": [a.model_dump() for a in attempt_actions],
                "validation_status_after": cur_val.validation_status,
                "errors_remaining": len(cur_val.errors),
                "warnings_remaining": len(cur_val.warnings),
            }
        )

        if not _needs_recovery(cur_val) or not made_change:
            break

    # If critical errors remain after bounded recovery, escalate to manual_review_required
    if cur_val.errors:
        escalate_act = RecoveryAction(
            action_id=f"rec_{len(all_actions) + 1:03d}",
            action_type="escalate_manual_review",
            reason=(
                f"{len(cur_val.errors)} critical validation error(s) remained after "
                f"{len(history)} recovery attempt(s)."
            ),
            attempt=len(history),
            status="escalated",
            outcome_summary="Blocked authoritative evaluation; flagged manual_review_required.",
        )
        all_actions.append(escalate_act)
        cur_val.recovery_actions = list(all_actions)
        cur_val.validation_status = "manual_review_required"
        cur_val.evaluation_allowed = False
        history.append(
            {
                "attempt": len(history) + 1,
                "status": "escalated_manual_review",
                "errors_remaining": [e.model_dump() for e in cur_val.errors],
            }
        )

    return RecoveryOutcome(
        question_inventory=q_inv,
        answer_inventory=a_inv,
        mapping=cur_map,
        validation=cur_val,
        recovery_history=history,
        recovery_required=True,
    )
