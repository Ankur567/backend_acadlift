"""Pydantic response models for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SubmissionCreated(BaseModel):
    id: str
    status: Literal["queued"]


class SubmissionSummary(BaseModel):
    id: str
    status: Literal["queued", "ocr", "analyzing", "completed", "manual_review_required", "failed"]
    message: str = ""
    assessment_name: str | None = None
    subject: str | None = None
    board: str | None = None
    class_name: str | None = None
    current_stage: str | None = None
    progress_percent: int | None = None
    questions_processed: int | None = None
    questions_requiring_review: int | None = None
    created_at: str | None = None
    updated_at: str | None = None
    error: str | None = None


class SubmissionListResponse(BaseModel):
    items: list[SubmissionSummary] = Field(default_factory=list)


class S3ObjectRef(BaseModel):
    key: str
    url: str


class S3Artifacts(BaseModel):
    bucket: str
    prefix: str
    mmd: list[S3ObjectRef] = Field(default_factory=list)
    images: list[S3ObjectRef] = Field(default_factory=list)
    paper: list[S3ObjectRef] = Field(default_factory=list)
    preview_url: str | None = None
    source_pdf_url: str | None = None


class SubmissionStatus(BaseModel):
    id: str
    status: Literal["queued", "ocr", "analyzing", "completed", "manual_review_required", "failed"]
    message: str
    error: str | None = None
    manifest: dict[str, Any] = Field(default_factory=dict)
    report: dict[str, Any] | None = None
    s3: S3Artifacts | None = None
    updated_at: str | None = None
    current_stage: str | None = None
    progress_percent: int | None = None
    questions_processed: int | None = None
    questions_requiring_review: int | None = None
    workflow_version: str | None = None
