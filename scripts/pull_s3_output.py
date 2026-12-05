"""Download previously uploaded S3 OCR & analysis artifacts into backend/output/ for local testing.

Usage (from backend/):
  acadvenv/bin/python scripts/pull_s3_output.py <job_id>
  acadvenv/bin/python scripts/pull_s3_output.py --latest 3
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import OUTPUT_DIR, load_env  # noqa: E402
from app.services.pipeline import local_output_dir_for  # noqa: E402
from app.storage.s3 import (  # noqa: E402
    get_json,
    get_object_bytes,
    list_keys,
    list_objects_meta,
    submission_prefix,
)

_JOB_ID_RE = re.compile(r"^submissions/([0-9a-f]{32})/(?:manifest|status)\.json$")


def _local_rel_for_s3_key(relative: str, *, has_separate_sides: bool) -> list[Path]:
    """Map S3 submission keys back into the local OCR pack layout (mmd/images/*)."""
    paths: list[Path] = []
    if relative.startswith(("questions/images/", "answers/images/")):
        side, _, rest = relative.partition("/images/")
        paths.append(Path(side) / "mmd" / "images" / rest)
        return paths
    if relative.startswith("images/"):
        rest = relative[len("images/") :]
        if not has_separate_sides:
            paths.append(Path("mmd") / "images" / rest)
        return paths
    if has_separate_sides and relative in {"lines.json", "paper.html"} or (
        has_separate_sides and relative.startswith("mmd/")
    ):
        # Top-level mirror of answers/ in separate mode; already downloaded under answers/.
        return []
    paths.append(Path(relative))
    return paths


def pull_job(job_id: str) -> Path:
    prefix = submission_prefix(job_id)
    manifest = get_json(f"{prefix}/manifest.json") or {}
    status = get_json(f"{prefix}/status.json") or {}
    if not manifest and isinstance(status.get("manifest"), dict):
        manifest = status["manifest"]

    run_dir = local_output_dir_for(job_id, manifest) or (OUTPUT_DIR / job_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    keys = list_keys(f"{prefix}/")
    if not keys:
        raise SystemExit(f"No S3 objects found under {prefix}/")

    plen = len(prefix) + 1
    relatives = [k[plen:] for k in keys if len(k) > plen]
    has_separate_sides = any(r.startswith("questions/") for r in relatives)

    count = 0
    for key in keys:
        rel = key[plen:]
        targets = _local_rel_for_s3_key(rel, has_separate_sides=has_separate_sides)
        if not targets:
            continue
        body, _ = get_object_bytes(key)
        for target in targets:
            dest = run_dir / target
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
            count += 1

    print(f"Pulled {count} file(s) for {job_id} -> {run_dir}")
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Pull S3 OCR + analysis artifacts into backend/output/.")
    parser.add_argument("job_id", nargs="?", help="32-char hex submission job ID")
    parser.add_argument("--latest", type=int, default=0, help="Pull the N most recent submissions from S3")
    args = parser.parse_args()

    load_env()
    if args.job_id:
        pull_job(args.job_id.strip())
        return 0
    if args.latest > 0:
        seen: list[str] = []
        for entry in list_objects_meta("submissions/", sort_newest=True):
            m = _JOB_ID_RE.match(entry["key"])
            if m and m.group(1) not in seen:
                seen.append(m.group(1))
                if len(seen) >= args.latest:
                    break
        if not seen:
            print("No submissions found in S3.")
            return 0
        for jid in seen:
            pull_job(jid)
        return 0

    parser.error("Provide a <job_id> or --latest N")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
