"""Backfill pre-existing ownerless S3 submissions to a Cognito user account.

Usage (from backend/):
  acadvenv/bin/python scripts/backfill_user_submissions.py --email you@example.com
  acadvenv/bin/python scripts/backfill_user_submissions.py --owner-sub <cognito-sub>
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.bedrock import session as aws_session  # noqa: E402
from app.core.auth import cognito_region, cognito_user_pool_id  # noqa: E402
from app.core.config import aws_profile, load_env  # noqa: E402
from app.services.jobs import mirror_submission_index  # noqa: E402
from app.storage.s3 import get_json, list_objects_meta, submission_prefix  # noqa: E402

_JOB_ID_RE = re.compile(r"^submissions/([0-9a-f]{32})/(?:status|manifest)\.json$")


def _resolve_cognito_sub(email: str | None) -> tuple[str, str | None]:
    load_env()
    client = aws_session(profile=aws_profile(), region=cognito_region()).client(
        "cognito-idp", region_name=cognito_region()
    )
    pool_id = cognito_user_pool_id()
    kwargs = {"UserPoolId": pool_id, "Limit": 60}
    if email:
        kwargs["Filter"] = f'email = "{email.strip()}"'
    resp = client.list_users(**kwargs)
    users = resp.get("Users") or []
    if not users:
        raise SystemExit(
            f"No Cognito user found in pool {pool_id}"
            + (f" matching email={email}" if email else "")
        )
    if len(users) > 1 and not email:
        emails = [
            next((a["Value"] for a in u.get("Attributes", []) if a["Name"] == "email"), u["Username"])
            for u in users
        ]
        raise SystemExit(
            f"Multiple Cognito users found ({', '.join(emails)}). Pass --email or --owner-sub."
        )
    attrs = {a["Name"]: a["Value"] for a in users[0].get("Attributes", [])}
    return attrs["sub"], attrs.get("email")


def main() -> int:
    parser = argparse.ArgumentParser(description="Attach legacy S3 submissions to your Cognito user.")
    parser.add_argument("--owner-sub", help="Target Cognito user sub UUID")
    parser.add_argument("--email", help="Look up Cognito user sub by email")
    parser.add_argument("--dry-run", action="store_true", help="List matching jobs without writing")
    args = parser.parse_args()

    load_env()
    if args.owner_sub:
        owner_sub, owner_email = args.owner_sub.strip(), args.email
    else:
        owner_sub, owner_email = _resolve_cognito_sub(args.email)

    all_objects = list_objects_meta("submissions/", sort_newest=True)
    seen_jobs: dict[str, str] = {}
    for entry in all_objects:
        match = _JOB_ID_RE.match(entry["key"])
        if match and match.group(1) not in seen_jobs:
            seen_jobs[match.group(1)] = entry["last_modified"]

    claimed = 0
    skipped = 0
    for job_id, last_mod in seen_jobs.items():
        prefix = submission_prefix(job_id)
        status = get_json(f"{prefix}/status.json")
        manifest = get_json(f"{prefix}/manifest.json") or {}
        if status is None and not manifest:
            continue
        payload = dict(status or {})
        merged_manifest = dict(manifest)
        if isinstance(payload.get("manifest"), dict):
            merged_manifest.update(payload["manifest"])

        existing_owner = payload.get("owner_sub") or merged_manifest.get("owner_sub")
        if existing_owner and existing_owner != owner_sub:
            skipped += 1
            continue

        report = get_json(f"{prefix}/analysis.json")
        merged_manifest["id"] = job_id
        merged_manifest["owner_sub"] = owner_sub
        if report and report.get("subject_guess") and not merged_manifest.get("subject"):
            merged_manifest["subject"] = report.get("subject_guess")

        payload.setdefault("id", job_id)
        payload["owner_sub"] = owner_sub
        if owner_email:
            payload["owner_email"] = owner_email
        payload["manifest"] = merged_manifest
        payload.setdefault("status", "completed" if report else "failed")
        payload.setdefault("message", "Analysis complete" if report else "Recovered submission")
        payload.setdefault("created_at", payload.get("updated_at") or last_mod)
        payload.setdefault("updated_at", last_mod or payload.get("created_at"))

        if args.dry_run:
            print(f"[dry-run] would index {job_id} ({merged_manifest.get('assessment_name') or 'Untitled'}) -> {owner_sub}")
        else:
            mirror_submission_index(payload, report=report)
            print(f"Indexed {job_id} ({merged_manifest.get('assessment_name') or 'Untitled'}) -> {owner_sub}")
        claimed += 1

    print(f"Done: {claimed} indexed for {owner_sub} ({skipped} owned by other users skipped).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
