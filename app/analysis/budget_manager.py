"""Adaptive, concurrency-safe, stage-reserved verification budget manager (AcadLift V4.2).

Replaces flat hardcoded call limits (`max_calls = 12`) with a submission-aware budget
that reserves guaranteed call allocations for critical verification stages so no single
stage (such as mapping ambiguity resolution) can ever starve question verification,
early answer-page visual recovery, or header teacher-marks verification.
"""

from __future__ import annotations

import threading
from typing import Any

from app.analysis.schemas_v4_2 import (
    ExaminationPreflight,
    StageBudgetAllocation,
    VerificationBudgetReport,
)

STAGE_BUCKETS = (
    "question_structure",
    "early_answer_pages",
    "targeted_transcription",
    "correction_verification",
    "mapping_ambiguity",
    "teacher_marks",
    "final_recovery",
)


def classify_stage_bucket(stage_name: str) -> str:
    """Map any VisualVerifier stage identifier to its reserved budget bucket."""
    s = (stage_name or "").strip().lower()
    if s.startswith("visual_verify_q") or "question" in s:
        return "question_structure"
    if s.startswith("early_page_recover"):
        return "early_answer_pages"
    if s.startswith("visual_verify_a") or s.startswith("graphical_mcq") or "transcri" in s:
        return "targeted_transcription"
    if s.startswith("verify_header_marks") or "header_marks" in s:
        return "teacher_marks"
    if s.startswith("high_res_verify") or "correction" in s:
        return "correction_verification"
    if s.startswith("map_resolve") or "mapping" in s:
        return "mapping_ambiguity"
    return "final_recovery"


class AdaptiveVerificationBudget:
    """Thread-safe, stage-reserved, deduplicating verification budget."""

    def __init__(
        self,
        *,
        question_page_count: int = 2,
        answer_page_count: int = 4,
        diagram_count: int = 0,
        ocr_anomaly_count: int = 0,
        low_confidence_pages: int = 0,
        max_input_tokens: int = 180_000,
        max_output_tokens: int = 45_000,
        max_retries: int = 2,
        base_backoff_sec: float = 0.6,
        total_call_cap_override: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec

        q_pages = max(1, int(question_page_count or 1))
        a_pages = max(1, int(answer_page_count or 1))
        anoms = max(0, int(ocr_anomaly_count or 0))
        diags = max(0, int(diagram_count or 0))

        self._computation_inputs = {
            "question_page_count": q_pages,
            "answer_page_count": a_pages,
            "diagram_count": diags,
            "ocr_anomaly_count": anoms,
            "low_confidence_pages": max(0, int(low_confidence_pages or 0)),
        }

        # Stage reservations guarantee critical stages are NEVER starved!
        self.allocations: dict[str, StageBudgetAllocation] = {
            "question_structure": StageBudgetAllocation(
                stage_name="question_structure",
                reserved_calls=q_pages,
                max_calls=max(2, q_pages + 1),
            ),
            "early_answer_pages": StageBudgetAllocation(
                stage_name="early_answer_pages",
                reserved_calls=a_pages,
                max_calls=max(2, a_pages + 2),
            ),
            "targeted_transcription": StageBudgetAllocation(
                stage_name="targeted_transcription",
                reserved_calls=max(a_pages, min(a_pages + 2, anoms + (1 if diags else 0) + a_pages)),
                max_calls=max(4, a_pages + 3),
            ),
            "correction_verification": StageBudgetAllocation(
                stage_name="correction_verification",
                reserved_calls=min(6, max(3, a_pages + 2)),
                max_calls=max(6, a_pages + 4),
            ),
            "mapping_ambiguity": StageBudgetAllocation(
                stage_name="mapping_ambiguity",
                reserved_calls=2,
                max_calls=max(4, min(8, a_pages + 1)),
            ),
            "teacher_marks": StageBudgetAllocation(
                stage_name="teacher_marks",
                reserved_calls=1,
                max_calls=2,
            ),
            "final_recovery": StageBudgetAllocation(
                stage_name="final_recovery",
                reserved_calls=2,
                max_calls=4,
            ),
        }

        sum_reserved = sum(a.reserved_calls for a in self.allocations.values())
        computed_cap = sum_reserved + max(4, min(8, a_pages))
        self.max_calls = int(total_call_cap_override) if total_call_cap_override is not None else computed_cap

        self.calls_used: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.images_sent: int = 0
        self.estimated_cost_usd: float = 0.0
        self.exhaustion_reasons: list[str] = []
        self._dedupe_cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_preflight(cls, preflight: ExaminationPreflight) -> "AdaptiveVerificationBudget":
        return cls(
            question_page_count=preflight.question_page_count or 1,
            answer_page_count=preflight.answer_page_count or 1,
            diagram_count=preflight.characteristics.diagram_count,
            ocr_anomaly_count=preflight.characteristics.ocr_anomaly_count,
            low_confidence_pages=len(preflight.characteristics.low_confidence_pages),
        )

    def get_cached(self, request_key: str | None, *, stage: str = "") -> dict[str, Any] | None:
        if not request_key:
            return None
        with self._lock:
            hit = self._dedupe_cache.get(request_key)
            if hit is not None:
                bucket = classify_stage_bucket(stage)
                if bucket in self.allocations:
                    self.allocations[bucket].deduplicated_hits += 1
            return hit

    def set_cached(self, request_key: str | None, payload: dict[str, Any]) -> None:
        if not request_key:
            return
        with self._lock:
            self._dedupe_cache[request_key] = payload

    def release_stage_reservation(self, stage_bucket: str) -> None:
        """Release unused reserved calls for a completed stage back into the flexible pool."""
        with self._lock:
            alloc = self.allocations.get(stage_bucket)
            if alloc is not None and alloc.reserved_calls > alloc.used_calls:
                alloc.reserved_calls = alloc.used_calls

    def can_spend(self, stage: str = "final_recovery") -> tuple[bool, str | None]:
        bucket = classify_stage_bucket(stage)
        with self._lock:
            alloc = self.allocations[bucket]
            if self.input_tokens >= self.max_input_tokens:
                msg = f"Verification token budget exhausted (input_tokens={self.input_tokens}/{self.max_input_tokens})."
                alloc.skipped_calls += 1
                alloc.exhausted = True
                if msg not in self.exhaustion_reasons:
                    self.exhaustion_reasons.append(msg)
                return False, msg
            if self.output_tokens >= self.max_output_tokens:
                msg = f"Verification output token budget exhausted ({self.output_tokens}/{self.max_output_tokens})."
                alloc.skipped_calls += 1
                alloc.exhausted = True
                if msg not in self.exhaustion_reasons:
                    self.exhaustion_reasons.append(msg)
                return False, msg

            if alloc.used_calls >= alloc.max_calls:
                msg = f"Stage '{bucket}' call cap exhausted ({alloc.used_calls}/{alloc.max_calls})."
                alloc.skipped_calls += 1
                alloc.exhausted = True
                if msg not in self.exhaustion_reasons:
                    self.exhaustion_reasons.append(msg)
                return False, msg

            # Always allow a stage to spend within its own reserved_calls unless total cap is hit
            if self.calls_used >= self.max_calls:
                msg = f"Total verification call budget exhausted ({self.calls_used}/{self.max_calls})."
                alloc.skipped_calls += 1
                alloc.exhausted = True
                if msg not in self.exhaustion_reasons:
                    self.exhaustion_reasons.append(msg)
                return False, msg

            # If spending ABOVE this stage's reserved_calls, verify we don't encroach on OTHER stages' unused reservations!
            if alloc.used_calls >= alloc.reserved_calls:
                other_unused_reserved = sum(
                    max(0, other.reserved_calls - other.used_calls)
                    for name, other in self.allocations.items()
                    if name != bucket
                )
                remaining_total = self.max_calls - self.calls_used
                if remaining_total <= other_unused_reserved:
                    msg = (
                        f"Stage '{bucket}' reached reserved allocation ({alloc.used_calls}/{alloc.reserved_calls}); "
                        f"remaining {remaining_total} call(s) are reserved for other critical stages."
                    )
                    alloc.skipped_calls += 1
                    alloc.exhausted = True
                    if msg not in self.exhaustion_reasons:
                        self.exhaustion_reasons.append(msg)
                    return False, msg

            return True, None

    def record(
        self,
        usage: dict[str, Any] | None,
        *,
        stage: str = "final_recovery",
        image_count: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        bucket = classify_stage_bucket(stage)
        with self._lock:
            self.calls_used += 1
            self.images_sent += int(image_count or 0)
            self.estimated_cost_usd = round(self.estimated_cost_usd + float(estimated_cost_usd or 0.0), 6)
            if bucket in self.allocations:
                self.allocations[bucket].used_calls += 1
            if isinstance(usage, dict):
                self.input_tokens += int(usage.get("inputTokens") or 0)
                self.output_tokens += int(usage.get("outputTokens") or 0)

    def to_report(self) -> VerificationBudgetReport:
        with self._lock:
            return VerificationBudgetReport(
                total_call_cap=self.max_calls,
                total_calls_used=self.calls_used,
                total_skipped_calls=sum(a.skipped_calls for a in self.allocations.values()),
                total_deduplicated_hits=sum(a.deduplicated_hits for a in self.allocations.values()),
                total_images_sent=self.images_sent,
                total_input_tokens=self.input_tokens,
                total_output_tokens=self.output_tokens,
                total_estimated_cost_usd=round(self.estimated_cost_usd, 6),
                max_input_tokens=self.max_input_tokens,
                max_output_tokens=self.max_output_tokens,
                budget_exhausted=bool(self.exhaustion_reasons),
                exhaustion_reasons=list(self.exhaustion_reasons),
                stage_allocations={k: v.model_copy(deep=True) for k, v in self.allocations.items()},
                computation_inputs=dict(self._computation_inputs),
            )

    def to_dict(self) -> dict[str, Any]:
        return self.to_report().model_dump()
