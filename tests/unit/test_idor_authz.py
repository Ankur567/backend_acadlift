"""Unit tests for per-user submission listing and IDOR ownership checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.core.auth import CognitoClaims, get_current_user
from app.core.authz import assert_submission_owner
from app.main import app
from app.services import jobs


USER_A = CognitoClaims(sub="11111111-1111-1111-1111-111111111111", email="alice@example.com")
USER_B = CognitoClaims(sub="22222222-2222-2222-2222-222222222222", email="bob@example.com")


@pytest.fixture()
def isolated_s3_and_jobs(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """Fake in-memory S3 JSON store + clean in-memory jobs table."""
    fake_s3: dict[str, dict[str, Any]] = {}

    monkeypatch.setattr(jobs, "database_enabled", lambda: False)
    monkeypatch.setattr(jobs, "bucket_configured", lambda: True)

    def _put_json(payload: dict[str, Any], key: str) -> None:
        fake_s3[key] = dict(payload)

    def _get_json(key: str) -> dict[str, Any] | None:
        val = fake_s3.get(key)
        return dict(val) if val is not None else None

    def _list_meta(prefix: str, *, sort_newest: bool = True) -> list[dict[str, Any]]:
        items = [
            {
                "key": key,
                "last_modified": str(val.get("updated_at") or val.get("created_at") or ""),
            }
            for key, val in fake_s3.items()
            if key.startswith(prefix)
        ]
        if sort_newest:
            items.sort(key=lambda e: (e["last_modified"], e["key"]), reverse=True)
        return items

    monkeypatch.setattr(jobs, "put_json", _put_json)
    monkeypatch.setattr(jobs, "get_json", _get_json)
    monkeypatch.setattr(jobs, "list_objects_meta", _list_meta)
    monkeypatch.setattr(jobs, "artifact_links", lambda job_id: {
        "bucket": "test-bucket",
        "prefix": f"submissions/{job_id}/",
        "mmd": [],
        "images": [],
        "paper": [],
        "preview_url": f"/api/v1/submissions/{job_id}/preview",
        "source_pdf_url": f"/api/v1/submissions/{job_id}/files/source.pdf",
    })
    # Prevent background worker from pulling queued jobs during unit tests.
    monkeypatch.setattr(jobs, "ensure_worker", lambda: None)

    with jobs._lock:
        saved_jobs = dict(jobs._jobs)
        saved_owners = dict(jobs._owner_cache)
        jobs._jobs.clear()
        jobs._owner_cache.clear()
    try:
        yield fake_s3
    finally:
        with jobs._lock:
            jobs._jobs.clear()
            jobs._jobs.update(saved_jobs)
            jobs._owner_cache.clear()
            jobs._owner_cache.update(saved_owners)


def test_assert_submission_owner_blocks_cross_user() -> None:
    from fastapi import HTTPException

    # Owner matches -> allowed
    assert_submission_owner(USER_A.sub, USER_A)
    # Pre-auth legacy submission without owner_sub -> direct link still works
    assert_submission_owner(None, USER_B)
    # Different user -> 404 (no IDOR leak)
    with pytest.raises(HTTPException) as exc_info:
        assert_submission_owner(USER_A.sub, USER_B)
    assert exc_info.value.status_code == 404


def test_list_and_get_submissions_scoped_per_user(
    isolated_s3_and_jobs: dict[str, dict[str, Any]],
    tmp_path: Path,
) -> None:
    rec_a1 = jobs.create_job(
        tmp_path / "a1",
        {"assessment_name": "Physics Unit Test 1", "board": "ICSE", "subject": "Physics"},
        [],
        owner_sub=USER_A.sub,
        owner_email=USER_A.email,
    )
    rec_b1 = jobs.create_job(
        tmp_path / "b1",
        {"assessment_name": "Bob Chemistry Paper", "board": "CBSE", "subject": "Chemistry"},
        [],
        owner_sub=USER_B.sub,
        owner_email=USER_B.email,
    )
    rec_a2 = jobs.create_job(
        tmp_path / "a2",
        {"assessment_name": "Physics Unit Test 2", "board": "ICSE"},
        [],
        owner_sub=USER_A.sub,
        owner_email=USER_A.email,
    )
    # Simulate server restart (clear RAM, ensure S3 index alone serves history & IDOR guard).
    with jobs._lock:
        jobs._jobs.clear()
        jobs._owner_cache.clear()

    current = {"user": USER_A}
    app.dependency_overrides[get_current_user] = lambda: current["user"]
    try:
        client = TestClient(app)

        # User A sees only their 2 submissions, newest first.
        res_a = client.get("/api/v1/submissions?limit=30")
        assert res_a.status_code == 200
        items_a = res_a.json()["items"]
        assert [item["id"] for item in items_a] == [rec_a2.id, rec_a1.id]
        assert items_a[0]["assessment_name"] == "Physics Unit Test 2"
        assert items_a[1]["subject"] == "Physics"

        # User A cannot read User B's submission (404 IDOR defense).
        forbidden = client.get(f"/api/v1/submissions/{rec_b1.id}")
        assert forbidden.status_code == 404

        # User A can read their own submission from S3 after restart.
        own = client.get(f"/api/v1/submissions/{rec_a1.id}")
        assert own.status_code == 200
        assert own.json()["id"] == rec_a1.id

        # Switch to User B -> sees only Bob's submission.
        current["user"] = USER_B
        res_b = client.get("/api/v1/submissions?limit=30")
        assert res_b.status_code == 200
        items_b = res_b.json()["items"]
        assert [item["id"] for item in items_b] == [rec_b1.id]
        assert items_b[0]["assessment_name"] == "Bob Chemistry Paper"
    finally:
        app.dependency_overrides.pop(get_current_user, None)
