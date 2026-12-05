"""Submission create/list/status/preview/file routes."""

from __future__ import annotations

import re
import shutil

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response

from app.analysis.pipeline_v4_1 import apply_teacher_review_update
from app.analysis.schemas_v4_1 import TeacherReviewRequest
from app.api.schemas import (
    SubmissionCreated,
    SubmissionListResponse,
    SubmissionStatus,
    SubmissionSummary,
)
from app.core.auth import CurrentUser, get_current_user
from app.core.authz import assert_submission_owner, assert_teacher_reviewer
from app.core.exceptions import AnalyzeError, UploadRejected
from app.services.jobs import (
    create_job,
    list_user_submissions,
    submission_owner,
    submission_view,
)
from app.services.paper_html import build_paper_html
from app.services.syllabus import normalize_board
from app.services.uploads import accept_uploads, normalize_input_mode
from app.storage.s3 import (
    bucket_configured,
    content_type_for,
    get_object_bytes,
    list_keys,
    put_json,
    submission_prefix,
)

router = APIRouter(tags=["submissions"], dependencies=[Depends(get_current_user)])

_JOB_ID = re.compile(r"[0-9a-f]{32}")
_SAFE_RELATIVE = re.compile(
    r"^(?:paper\.html|images|mmd|page_renders|question_page_renders|answer_crops|questions|answers|input)/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$"
    r"|^paper\.html$"
    r"|^source\.pdf$"
    r"|^answer\.pdf$"
    r"|^question_paper\.pdf$"
    r"|^questions\.md$"
    r"|^mapping_validation\.json$"
    r"|^multidimensional_validation\.json$"
    r"|^evaluation_validation\.json$"
    r"|^learning_profile_validation\.json$"
    r"|^evidence_manifest\.json$"
)


def _clean(value: str | None, limit: int = 500) -> str | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    return text[:limit]


@router.get("/api/v1/submissions", response_model=SubmissionListResponse)
def list_submissions(
    user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=100),
) -> SubmissionListResponse:
    """List submissions created by the authenticated user (newest first)."""
    items = [
        SubmissionSummary.model_validate(item)
        for item in list_user_submissions(user.sub, limit=limit)
    ]
    return SubmissionListResponse(items=items)


@router.post("/api/v1/submissions", status_code=202, response_model=SubmissionCreated)
async def create_submission(
    user: CurrentUser,
    files: list[UploadFile] = File(default=[]),
    question_files: list[UploadFile] = File(default=[]),
    answer_files: list[UploadFile] = File(default=[]),
    input_mode: str = Form(default="combined"),
    assessment_name: str | None = Form(default=None),
    class_name: str | None = Form(default=None),
    subject: str | None = Form(default=None),
    chapter: str | None = Form(default=None),
    board: str | None = Form(default="ICSE"),
) -> SubmissionCreated:
    try:
        resolved_board = normalize_board(board)
        resolved_mode = normalize_input_mode(input_mode)
    except AnalyzeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UploadRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        work_dir, manifest, stored_files = await accept_uploads(
            input_mode=resolved_mode,
            files=files or [],
            question_files=question_files or [],
            answer_files=answer_files or [],
        )
    except UploadRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    manifest.update(
        assessment_name=_clean(assessment_name),
        class_name=_clean(class_name),
        subject=_clean(subject),
        chapter=_clean(chapter),
        board=resolved_board,
    )
    try:
        record = create_job(
            work_dir,
            manifest,
            stored_files,
            owner_sub=user.sub,
            owner_email=user.email,
        )
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    return SubmissionCreated(id=record.id, status="queued")


@router.get("/api/v1/submissions/{job_id}", response_model=SubmissionStatus)
def get_submission(job_id: str, user: CurrentUser) -> SubmissionStatus:
    if _JOB_ID.fullmatch(job_id) is None:
        raise HTTPException(status_code=404, detail="Submission not found")
    try:
        payload = submission_view(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Submission not found") from None
    manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else {}
    owner_sub = payload.get("owner_sub") or manifest.get("owner_sub")
    assert_submission_owner(owner_sub, user)
    return SubmissionStatus.model_validate(payload)


@router.get("/api/v1/submissions/{job_id}/preview")
def get_submission_preview(job_id: str, user: CurrentUser) -> Response:
    """Full Mathpix paper HTML (MMD + diagrams), not individual crop tiles."""
    if _JOB_ID.fullmatch(job_id) is None:
        raise HTTPException(status_code=404, detail="Submission not found")
    try:
        owner_sub = submission_owner(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Submission not found") from None
    assert_submission_owner(owner_sub, user)

    prefix = submission_prefix(job_id)
    paper_key = f"{prefix}/paper.html"
    try:
        body, _content_type = get_object_bytes(paper_key)
        return Response(
            content=body,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "private, max-age=60"},
        )
    except FileNotFoundError:
        pass
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not read preview: {exc}") from exc

    mmd_keys = [key for key in list_keys(f"{prefix}/mmd/") if key.endswith(".mmd")]
    if not mmd_keys:
        raise HTTPException(status_code=404, detail="No Mathpix MMD found for this submission")
    try:
        mmd_bytes, _ = get_object_bytes(sorted(mmd_keys)[0])
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not read MMD: {exc}") from exc
    mmd_text = mmd_bytes.decode("utf-8", errors="replace")
    html_doc = build_paper_html(
        mmd_text,
        image_url=lambda name: f"/api/v1/submissions/{job_id}/files/images/{name}",
        title="Student paper (Mathpix OCR)",
    )
    return Response(
        content=html_doc.encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "private, max-age=60"},
    )


@router.get("/api/v1/submissions/{job_id}/files/{file_path:path}")
def get_submission_file(job_id: str, file_path: str, user: CurrentUser) -> Response:
    """Stream submission files from S3."""
    if _JOB_ID.fullmatch(job_id) is None:
        raise HTTPException(status_code=404, detail="Submission not found")
    relative = file_path.lstrip("/")
    if ".." in relative.split("/") or _SAFE_RELATIVE.fullmatch(relative) is None:
        raise HTTPException(status_code=404, detail="File not found")
    try:
        owner_sub = submission_owner(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Submission not found") from None
    assert_submission_owner(owner_sub, user)

    key = f"{submission_prefix(job_id)}/{relative}"
    try:
        body, content_type = get_object_bytes(key)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found") from None
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not read file from storage: {exc}") from exc
    return Response(
        content=body,
        media_type=content_type or content_type_for(key),
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.post("/api/v1/submissions/{job_id}/review/{question_id}")
def submit_teacher_review(
    job_id: str,
    question_id: str,
    review: TeacherReviewRequest,
    user: CurrentUser,
) -> dict:
    """Authorized teacher/admin review workflow to resolve transcription or evaluation uncertainty."""
    reviewer_role = assert_teacher_reviewer(user)
    if _JOB_ID.fullmatch(job_id) is None:
        raise HTTPException(status_code=404, detail="Submission not found")
    try:
        payload = submission_view(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Submission not found") from None

    report = payload.get("report")
    if not isinstance(report, dict) or not isinstance(report.get("v4_1"), dict):
        raise HTTPException(status_code=409, detail="Submission does not have a V4.1 analysis report ready for review")

    try:
        updated_report, audit = apply_teacher_review_update(
            report,
            submission_id=job_id,
            question_id=question_id,
            review_req=review,
            reviewer_sub=user.sub,
            reviewer_email=user.email,
            reviewer_role=reviewer_role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if bucket_configured():
        prefix = submission_prefix(job_id)
        put_json(updated_report, f"{prefix}/analysis.json")
        put_json(updated_report["v4_1"], f"{prefix}/frontend_analysis_v4_1.json")

    return {
        "status": "updated",
        "audit_record": audit.model_dump(),
        "v4_1": updated_report["v4_1"],
    }
