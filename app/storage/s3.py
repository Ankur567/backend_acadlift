"""Store submission artifacts in S3."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from botocore.config import Config
from botocore.exceptions import ClientError

from app.analysis.bedrock import session
from app.core.config import aws_profile, aws_region, load_env
from app.core.exceptions import S3ConfigError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
_MISSING = {"NoSuchKey", "404", "NotFound"}


def bucket_name() -> str:
    load_env()
    name = (os.environ.get("S3_BUCKET") or "").strip()
    if not name:
        raise S3ConfigError("Set S3_BUCKET in backend/.env")
    return name


def bucket_configured() -> bool:
    load_env()
    return bool((os.environ.get("S3_BUCKET") or "").strip())


def submission_prefix(job_id: str) -> str:
    return f"submissions/{job_id}"


def _safe_owner_segment(owner_sub: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._:-]", "_", (owner_sub or "").strip())
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("Invalid owner_sub")
    return cleaned


def user_submissions_prefix(owner_sub: str) -> str:
    return f"users/{_safe_owner_segment(owner_sub)}/submissions"


def user_submission_key(owner_sub: str, job_id: str) -> str:
    return f"{user_submissions_prefix(owner_sub)}/{job_id}.json"


def content_type_for(path: Path | str) -> str:
    suffix = Path(path).suffix.lower()
    return {
        ".pdf": "application/pdf",
        ".json": "application/json",
        ".md": "text/markdown; charset=utf-8",
        ".mmd": "text/plain; charset=utf-8",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
    }.get(suffix, "application/octet-stream")


@lru_cache(maxsize=1)
def _client():
    """Regional SigV4 client so browser-facing URLs hit the right S3 endpoint."""
    load_env()
    profile = aws_profile()
    region = aws_region()
    return session(profile=profile, region=region).client(
        "s3",
        region_name=region,
        endpoint_url=f"https://s3.{region}.amazonaws.com",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "virtual"},
        ),
    )


def upload_file(local: Path, key: str) -> None:
    _client().upload_file(
        str(local),
        bucket_name(),
        key,
        ExtraArgs={"ContentType": content_type_for(local)},
    )


def put_json(payload: dict[str, Any], key: str) -> None:
    body = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _client().put_object(
        Bucket=bucket_name(),
        Key=key,
        Body=body,
        ContentType="application/json",
    )


def get_json(key: str) -> dict[str, Any] | None:
    try:
        response = _client().get_object(Bucket=bucket_name(), Key=key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _MISSING:
            return None
        raise
    payload = json.loads(response["Body"].read())
    if not isinstance(payload, dict):
        raise S3ConfigError(f"Expected a JSON object at s3://{bucket_name()}/{key}")
    return payload


def list_keys(prefix: str) -> list[str]:
    return [item["key"] for item in list_objects_meta(prefix, sort_newest=False)]


def list_objects_meta(prefix: str, *, sort_newest: bool = True) -> list[dict[str, Any]]:
    client = _client()
    bucket = bucket_name()
    items: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        for item in page.get("Contents") or []:
            key = item.get("Key")
            if isinstance(key, str) and key and not key.endswith("/"):
                last_mod = item.get("LastModified")
                items.append(
                    {
                        "key": key,
                        "last_modified": last_mod.isoformat() if hasattr(last_mod, "isoformat") else "",
                    }
                )
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    if sort_newest:
        items.sort(key=lambda entry: (entry.get("last_modified") or "", entry["key"]), reverse=True)
    return items


def presign(key: str, expires: int = 3600) -> str:
    return _client().generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket_name(), "Key": key},
        ExpiresIn=expires,
    )


def get_object_bytes(key: str) -> tuple[bytes, str]:
    try:
        response = _client().get_object(Bucket=bucket_name(), Key=key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in _MISSING:
            raise FileNotFoundError(key) from exc
        raise
    body = response["Body"].read()
    content_type = response.get("ContentType") or content_type_for(key)
    return body, content_type


def public_file_url(job_id: str, relative_key: str) -> str:
    """Same-origin URL served by FastAPI (and the Next.js proxy)."""
    return f"/api/v1/submissions/{job_id}/files/{relative_key.lstrip('/')}"


def artifact_links(job_id: str) -> dict[str, Any]:
    prefix = submission_prefix(job_id) + "/"

    def links(keys: list[str]) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for key in keys:
            relative = key[len(prefix) :] if key.startswith(prefix) else key
            items.append({"key": key, "url": public_file_url(job_id, relative)})
        return items

    paper_key = f"{prefix}paper.html"
    paper_keys = [key for key in list_keys(prefix) if key == paper_key]
    return {
        "bucket": bucket_name(),
        "prefix": prefix,
        "mmd": links(list_keys(prefix + "mmd/")),
        "images": links(list_keys(prefix + "images/")),
        "paper": links(paper_keys),
        "preview_url": f"/api/v1/submissions/{job_id}/preview",
        # Always uploaded by the OCR pipeline as the teacher-facing original paper.
        "source_pdf_url": public_file_url(job_id, "source.pdf"),
    }
