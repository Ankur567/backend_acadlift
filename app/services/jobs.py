"""In-process queue for submission jobs, with per-user S3 + Postgres indexing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import queue
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.db.models import Submission
from app.db.session import database_enabled, session_scope
from app.services.pipeline import execute
from app.storage.s3 import (
    artifact_links,
    bucket_configured,
    get_json,
    list_objects_meta,
    put_json,
    submission_prefix,
    user_submission_key,
    user_submissions_prefix,
)

logger = logging.getLogger("acadlift.jobs")

_VALID_STATUSES = {"queued", "ocr", "analyzing", "completed", "manual_review_required", "failed"}

_jobs: dict[str, "JobRecord"] = {}
_owner_cache: dict[str, str | None] = {}
_lock = threading.Lock()
_pending: queue.Queue[str] = queue.Queue()
_worker_started = False
_worker_lock = threading.Lock()


@dataclass
class JobRecord:
    id: str
    status: str
    message: str
    manifest: dict[str, Any]
    stored_files: list[str]
    work_dir: str | None
    owner_sub: str | None = None
    owner_email: str | None = None
    error: str | None = None
    report: dict[str, Any] | None = None
    created_at: str = field(default_factory=lambda: _now())
    updated_at: str = field(default_factory=lambda: _now())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: str | None) -> datetime:
    if value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _normalize_status(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in _VALID_STATUSES else "analyzing"


def _status_body(record: JobRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "owner_sub": record.owner_sub,
        "owner_email": record.owner_email,
        "status": record.status,
        "message": record.message,
        "error": record.error,
        "manifest": record.manifest,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def summary_from_payload(
    payload: dict[str, Any],
    *,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else {}
    owner_sub = payload.get("owner_sub") or manifest.get("owner_sub")
    owner_email = payload.get("owner_email") or manifest.get("owner_email")
    subject = (
        payload.get("subject")
        or manifest.get("subject")
        or (report.get("subject_guess") if isinstance(report, dict) else None)
    )
    created_at = payload.get("created_at") or payload.get("updated_at")
    updated_at = payload.get("updated_at") or created_at
    return {
        "id": str(payload["id"]),
        "owner_sub": owner_sub,
        "owner_email": owner_email,
        "status": _normalize_status(payload.get("status")),
        "message": str(payload.get("message") or ""),
        "assessment_name": payload.get("assessment_name") or manifest.get("assessment_name"),
        "subject": subject,
        "board": payload.get("board") or manifest.get("board"),
        "class_name": payload.get("class_name") or manifest.get("class_name"),
        "created_at": created_at,
        "updated_at": updated_at,
        "error": payload.get("error"),
    }


def _apply(record: JobRecord, **changes: Any) -> dict[str, Any]:
    with _lock:
        for key, value in changes.items():
            setattr(record, key, value)
        record.updated_at = _now()
        return _status_body(record)


def _upsert_db_summary(summary: dict[str, Any], manifest: dict[str, Any] | None) -> None:
    owner_sub = summary.get("owner_sub")
    if not owner_sub or not database_enabled():
        return
    try:
        with session_scope() as session:
            row = session.get(Submission, summary["id"])
            if row is None:
                row = Submission(
                    id=summary["id"],
                    owner_sub=owner_sub,
                    owner_email=summary.get("owner_email"),
                    created_at=_parse_dt(summary.get("created_at")),
                )
                session.add(row)
            row.status = summary["status"]
            row.message = summary.get("message") or ""
            row.error = summary.get("error")
            row.assessment_name = summary.get("assessment_name")
            row.subject = summary.get("subject")
            row.board = summary.get("board")
            row.class_name = summary.get("class_name")
            if manifest is not None:
                row.manifest = manifest
            row.updated_at = _parse_dt(summary.get("updated_at"))
    except Exception:
        logger.warning("Could not persist submission %s to Postgres", summary.get("id"), exc_info=True)


def mirror_submission_index(
    payload: dict[str, Any],
    *,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist status.json, per-user S3 summary index, and optional Postgres row."""
    summary = summary_from_payload(payload, report=report)
    owner_sub = summary.get("owner_sub")
    with _lock:
        _owner_cache[summary["id"]] = owner_sub

    if bucket_configured():
        try:
            put_json(payload, f"{submission_prefix(payload['id'])}/status.json")
        except Exception:
            logger.warning("Could not mirror status for %s", payload.get("id"), exc_info=True)
        if owner_sub:
            try:
                put_json(summary, user_submission_key(owner_sub, summary["id"]))
            except Exception:
                logger.warning(
                    "Could not mirror user index for %s (owner=%s)",
                    summary["id"],
                    owner_sub,
                    exc_info=True,
                )

    manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else None
    _upsert_db_summary(summary, manifest)
    return summary


def ensure_worker() -> None:
    global _worker_started
    with _worker_lock:
        if _worker_started:
            return
        thread = threading.Thread(target=_worker_loop, name="submission-worker", daemon=True)
        thread.start()
        _worker_started = True


def create_job(
    work_dir: Path,
    manifest: dict[str, Any],
    stored_files: list[str],
    *,
    owner_sub: str | None = None,
    owner_email: str | None = None,
) -> JobRecord:
    job_id = uuid.uuid4().hex
    now = _now()
    public_manifest = {"id": job_id, **manifest}
    if owner_sub:
        public_manifest["owner_sub"] = owner_sub
    record = JobRecord(
        id=job_id,
        status="queued",
        message="Waiting to start",
        manifest=public_manifest,
        stored_files=list(stored_files),
        work_dir=str(work_dir),
        owner_sub=owner_sub,
        owner_email=owner_email,
        created_at=now,
        updated_at=now,
    )
    with _lock:
        _jobs[job_id] = record
        _owner_cache[job_id] = owner_sub
        payload = _status_body(record)
    mirror_submission_index(payload)
    ensure_worker()
    _pending.put(job_id)
    return record


def submission_owner(job_id: str) -> str | None:
    """Return owner_sub for a submission (or None for pre-auth legacy submissions).

    Raises KeyError if the submission does not exist in memory, Postgres, or S3.
    """
    with _lock:
        record = _jobs.get(job_id)
        if record is not None:
            return record.owner_sub
        if job_id in _owner_cache:
            return _owner_cache[job_id]

    if database_enabled():
        try:
            with session_scope() as session:
                row = session.get(Submission, job_id)
                if row is not None:
                    with _lock:
                        _owner_cache[job_id] = row.owner_sub
                    return row.owner_sub
        except Exception:
            logger.warning("Could not check submission owner in Postgres for %s", job_id, exc_info=True)

    if not bucket_configured():
        raise KeyError(job_id)
    stored = get_json(f"{submission_prefix(job_id)}/status.json")
    if stored is None:
        # Legacy runs uploaded directly without status.json might still have manifest.json.
        stored = get_json(f"{submission_prefix(job_id)}/manifest.json")
        if stored is None:
            raise KeyError(job_id)
    manifest = stored.get("manifest") if isinstance(stored.get("manifest"), dict) else {}
    owner = stored.get("owner_sub") or manifest.get("owner_sub")
    with _lock:
        _owner_cache[job_id] = owner
    return owner


def submission_view(job_id: str) -> dict[str, Any]:
    with _lock:
        record = _jobs.get(job_id)
        if record is not None:
            body = _status_body(record)
            report = record.report
        else:
            body = None
            report = None
    if body is None:
        if not bucket_configured():
            raise KeyError(job_id)
        stored = get_json(f"{submission_prefix(job_id)}/status.json")
        if stored is None:
            raise KeyError(job_id)
        body = stored
        manifest = body.get("manifest") if isinstance(body.get("manifest"), dict) else {}
        with _lock:
            _owner_cache[job_id] = body.get("owner_sub") or manifest.get("owner_sub")
    status = body.get("status")
    if status in {"completed", "manual_review_required"} and report is None and bucket_configured():
        report = get_json(f"{submission_prefix(job_id)}/analysis.json")
    body["report"] = report
    if isinstance(report, dict):
        body["workflow_version"] = report.get("workflow_version")
        qs = report.get("questions") or []
        body["questions_processed"] = len(qs)
        body["questions_requiring_review"] = sum(
            1 for q in qs if isinstance(q, dict) and q.get("needs_teacher_review")
        )
    body["s3"] = _artifacts(job_id) if bucket_configured() else None
    return body


def list_user_submissions(owner_sub: str, limit: int = 50) -> list[dict[str, Any]]:
    """Return newest-first submission summaries belonging strictly to ``owner_sub``."""
    if not owner_sub:
        return []
    capped = max(1, min(int(limit), 100))
    by_id: dict[str, dict[str, Any]] = {}

    if database_enabled():
        try:
            with session_scope() as session:
                stmt = (
                    select(Submission)
                    .where(Submission.owner_sub == owner_sub)
                    .order_by(Submission.updated_at.desc(), Submission.created_at.desc())
                    .limit(capped)
                )
                for row in session.scalars(stmt):
                    by_id[row.id] = {
                        "id": row.id,
                        "owner_sub": row.owner_sub,
                        "status": _normalize_status(row.status),
                        "message": row.message or "",
                        "assessment_name": row.assessment_name,
                        "subject": row.subject,
                        "board": row.board,
                        "class_name": row.class_name,
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                        "error": row.error,
                    }
        except Exception:
            logger.warning("Could not query Postgres submissions for %s", owner_sub, exc_info=True)

    with _lock:
        live_records = [
            summary_from_payload(_status_body(rec), report=rec.report)
            for rec in _jobs.values()
            if rec.owner_sub == owner_sub
        ]
    live_ids = {item["id"] for item in live_records}

    if bucket_configured():
        try:
            prefix = user_submissions_prefix(owner_sub) + "/"
            meta_items = list_objects_meta(prefix, sort_newest=True)[:capped]
            keys_to_fetch = [
                entry["key"]
                for entry in meta_items
                if Path(entry["key"]).stem not in live_ids
                and Path(entry["key"]).stem not in by_id
            ]

            def _fetch(key: str) -> dict[str, Any] | None:
                try:
                    return get_json(key)
                except Exception:
                    logger.warning("Could not read S3 summary %s", key, exc_info=True)
                    return None

            if keys_to_fetch:
                with ThreadPoolExecutor(max_workers=min(8, len(keys_to_fetch))) as pool:
                    for raw in pool.map(_fetch, keys_to_fetch):
                        if not isinstance(raw, dict) or not raw.get("id"):
                            continue
                        summary = summary_from_payload(raw)
                        if summary.get("owner_sub") == owner_sub:
                            by_id[summary["id"]] = summary
        except Exception:
            logger.warning("Could not list S3 user submissions for %s", owner_sub, exc_info=True)

    # Live in-memory worker state always wins over persisted snapshots.
    for item in live_records:
        by_id[item["id"]] = item

    ordered = sorted(
        by_id.values(),
        key=lambda item: (item.get("updated_at") or item.get("created_at") or "", item["id"]),
        reverse=True,
    )
    return ordered[:capped]


def _artifacts(job_id: str) -> dict[str, Any] | None:
    try:
        return artifact_links(job_id)
    except Exception:
        logger.warning("Could not list S3 artifacts for %s", job_id, exc_info=True)
        return None


def _worker_loop() -> None:
    while True:
        job_id = _pending.get()
        try:
            _run_job(job_id)
        except Exception:
            logger.exception("Worker failed for submission %s", job_id)
        finally:
            _pending.task_done()


def _run_job(job_id: str) -> None:
    with _lock:
        record = _jobs.get(job_id)
        work_dir = Path(record.work_dir) if record and record.work_dir else None
        stored_files = list(record.stored_files) if record else []
        manifest = dict(record.manifest) if record else {}
    if record is None or work_dir is None:
        return

    def on_status(status: str, message: str) -> None:
        mirror_submission_index(_apply(record, status=status, message=message, error=None))

    try:
        report = execute(
            job_id=record.id,
            work_dir=work_dir,
            manifest=manifest,
            stored_files=stored_files,
            on_status=on_status,
        )
        # Carry inferred subject into manifest/summary when user left subject hint blank.
        if isinstance(report, dict) and report.get("subject_guess") and not record.manifest.get("subject"):
            with _lock:
                record.manifest["subject"] = report["subject_guess"]
        final_status = (
            "manual_review_required"
            if isinstance(report, dict) and report.get("evaluation_blocked")
            else "completed"
        )
        final_message = (
            "Manual review required before authoritative grading"
            if final_status == "manual_review_required"
            else "Analysis complete"
        )
        mirror_submission_index(
            _apply(
                record,
                status=final_status,
                message=final_message,
                error=None,
                report=report,
            ),
            report=report,
        )
    except MemoryError:
        logger.exception("Submission %s ran out of memory", job_id)
        message = (
            "Analysis ran out of memory on this host. "
            "Try a shorter paper, or run on an instance with at least 1–2 GB RAM."
        )
        mirror_submission_index(_apply(record, status="failed", message=message, error=message))
    except Exception as exc:
        logger.exception("Submission %s failed", job_id)
        message = str(exc).strip() or exc.__class__.__name__
        mirror_submission_index(_apply(record, status="failed", message=message, error=message))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        _apply(record, work_dir=None)
