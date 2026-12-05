"""Mathpix PDF OCR client: upload a PDF, fetch lines.json + mmd.zip.

Requests conversion_formats mmd.zip, downloads lines.json and the zip,
unzips to MMD + images/, and writes a local preview.html.

Usage:
    python scripts/run_ocr.py Priyam_Class_10_Physics_test-1.pdf

Credentials (required):
    MATHPIX_APP_ID
    MATHPIX_APP_KEY

Optional: put them in backend/.env (loaded via python-dotenv).
"""

from __future__ import annotations

import argparse
import html
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

from app.core.config import BACKEND_ROOT, INPUTS_DIR, OUTPUT_DIR, load_env
from app.core.exceptions import MathpixError

ROOT = BACKEND_ROOT

API_BASE = "https://api.mathpix.com/v3"
POLL_INTERVAL_SEC = 2.0
POLL_TIMEOUT_SEC = 600.0
REQUEST_RETRIES = 3
REQUEST_RETRY_BACKOFF_SEC = 1.5

# line type -> accent color for preview cards
TYPE_COLORS = {
    "text": "#2563eb",
    "math": "#7c3aed",
    "table": "#059669",
    "table_cell": "#059669",
    "diagram": "#d97706",
    "figure": "#d97706",
    "caption": "#0891b2",
    "title": "#dc2626",
    "section": "#db2777",
    "code": "#4b5563",
    "pseudocode": "#4b5563",
    "equation": "#7c3aed",
    "page_info": "#9ca3af",
}


def _load_env() -> None:
    load_env()


def _credentials() -> tuple[str, str]:
    app_id = (os.environ.get("MATHPIX_APP_ID") or "").strip()
    app_key = (os.environ.get("MATHPIX_APP_KEY") or "").strip()
    if not app_id or not app_key:
        raise MathpixError(
            "Set MATHPIX_APP_ID and MATHPIX_APP_KEY "
            "(env vars or backend/.env — see backend/.env.example)."
        )
    return app_id, app_key


def _headers(app_id: str, app_key: str) -> dict[str, str]:
    return {"app_id": app_id, "app_key": app_key}


def _request(method: str, url: str, *, retries: int = REQUEST_RETRIES, **kwargs):
    """HTTP helper with short retries for transient Mathpix / network failures."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.request(method, url, **kwargs)
            # Retry briefly on gateway blips; leave 4xx (except 429) to callers.
            if response.status_code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(REQUEST_RETRY_BACKOFF_SEC * attempt)
                continue
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(REQUEST_RETRY_BACKOFF_SEC * attempt)
    if last_error is not None:
        raise MathpixError(f"Mathpix network failure after {retries} tries: {last_error}") from last_error
    raise MathpixError(f"Mathpix request failed after {retries} tries")


def validate_pdf(path: Path) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise MathpixError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise MathpixError(f"Not a PDF: {path}")
    if path.stat().st_size == 0:
        raise MathpixError(f"PDF is empty: {path}")
    return path


def resolve_pdf(name: str) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = INPUTS_DIR / path.name if path.parent == Path(".") else INPUTS_DIR / path
    return validate_pdf(path)


def images_to_pdf(image_paths: list[Path], dest: Path) -> Path:
    """Build a one-image-per-page PDF so photo uploads use the Mathpix PDF flow."""
    if not image_paths:
        raise MathpixError("No images to convert")
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover
        raise MathpixError("pymupdf is required to convert images into a PDF") from exc
    from PIL import Image, UnidentifiedImageError

    dest.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    try:
        for path in image_paths:
            try:
                with Image.open(path) as image:
                    if image.mode in ("RGBA", "LA") or (
                        image.mode == "P" and "transparency" in image.info
                    ):
                        rgba = image.convert("RGBA")
                        flattened = Image.new("RGB", rgba.size, (255, 255, 255))
                        flattened.paste(rgba, mask=rgba.split()[-1])
                        rgb = flattened
                    elif image.mode != "RGB":
                        rgb = image.convert("RGB")
                    else:
                        rgb = image
                    width, height = rgb.size
                    if width <= 0 or height <= 0:
                        raise MathpixError(f"Image has no pixels: {path.name}")
                    buffer = io.BytesIO()
                    rgb.save(buffer, format="JPEG", quality=90)
                    jpeg = buffer.getvalue()
            except (UnidentifiedImageError, OSError) as exc:
                raise MathpixError(f"Could not read image: {path.name}") from exc
            # Keep the scan's pixel dimensions at 150 DPI so the page is a real page size.
            dpi = 150
            page = document.new_page(
                width=max(width * 72 / dpi, 1),
                height=max(height * 72 / dpi, 1),
            )
            page.insert_image(page.rect, stream=jpeg)
        document.save(dest.as_posix())
    finally:
        document.close()
    if not dest.is_file() or dest.stat().st_size == 0:
        raise MathpixError("Failed to build a PDF from the uploaded images")
    return dest


def upload_pdf(path: Path, headers: dict[str, str]) -> str:
    options = {
        "conversion_formats": {"mmd.zip": True},
    }
    # Read once so retries do not depend on a consumed file handle.
    payload = path.read_bytes()
    response = _request(
        "POST",
        f"{API_BASE}/pdf",
        headers=headers,
        files={"file": (path.name, payload, "application/pdf")},
        data={"options_json": json.dumps(options)},
        timeout=120,
    )
    if response.status_code >= 400:
        raise MathpixError(
            f"Upload failed ({response.status_code}): {response.text[:500]}"
        )
    body = response.json()
    pdf_id = body.get("pdf_id")
    if not pdf_id:
        raise MathpixError(f"Upload response missing pdf_id: {body}")
    return pdf_id


def poll_until_done(pdf_id: str, headers: dict[str, str]) -> dict:
    deadline = time.monotonic() + POLL_TIMEOUT_SEC
    while time.monotonic() < deadline:
        response = _request(
            "GET",
            f"{API_BASE}/pdf/{pdf_id}",
            headers=headers,
            timeout=60,
        )
        if response.status_code >= 400:
            raise MathpixError(
                f"Status poll failed ({response.status_code}): {response.text[:500]}"
            )
        status_body = response.json()
        status = status_body.get("status")
        percent = status_body.get("percent_done")
        pages_done = status_body.get("num_pages_completed")
        pages = status_body.get("num_pages")
        print(
            f"  status={status} percent_done={percent} "
            f"pages={pages_done}/{pages}",
            flush=True,
        )
        if status == "completed":
            return status_body
        if status == "error":
            raise MathpixError(f"Mathpix processing error: {status_body}")
        time.sleep(POLL_INTERVAL_SEC)
    raise MathpixError(f"Timed out waiting for pdf_id={pdf_id}")


def _conversion_format_status(body: dict, fmt: str) -> str | None:
    """Return status string for a conversion format, if present."""
    conversion_status = body.get("conversion_status")
    if isinstance(conversion_status, dict):
        entry = conversion_status.get(fmt)
        if isinstance(entry, dict):
            return entry.get("status")
        if isinstance(entry, str):
            return entry
    formats = body.get("conversion_formats") or body.get("formats")
    if isinstance(formats, dict):
        entry = formats.get(fmt)
        if isinstance(entry, dict):
            return entry.get("status")
        if isinstance(entry, str):
            return entry
    return None


def poll_conversion(pdf_id: str, fmt: str, headers: dict[str, str]) -> dict:
    """Wait until a requested conversion format is ready to download."""
    deadline = time.monotonic() + POLL_TIMEOUT_SEC
    while time.monotonic() < deadline:
        response = _request(
            "GET",
            f"{API_BASE}/converter/{pdf_id}",
            headers=headers,
            timeout=60,
        )
        if response.status_code == 404:
            # Converter status may lag OCR completion briefly.
            time.sleep(POLL_INTERVAL_SEC)
            continue
        if response.status_code >= 400:
            raise MathpixError(
                f"Conversion poll failed ({response.status_code}): "
                f"{response.text[:500]}"
            )
        body = response.json()
        fmt_status = _conversion_format_status(body, fmt)
        print(f"  conversion {fmt}={fmt_status}", flush=True)
        if fmt_status == "completed":
            return body
        if fmt_status == "error":
            raise MathpixError(f"Mathpix conversion error for {fmt}: {body}")
        time.sleep(POLL_INTERVAL_SEC)
    raise MathpixError(f"Timed out waiting for conversion {fmt} on {pdf_id}")


def download_result(
    pdf_id: str, ext: str, headers: dict[str, str], dest: Path
) -> Path:
    response = _request(
        "GET",
        f"{API_BASE}/pdf/{pdf_id}.{ext}",
        headers=headers,
        timeout=120,
    )
    if response.status_code >= 400:
        raise MathpixError(
            f"Download .{ext} failed ({response.status_code}): {response.text[:500]}"
        )
    dest.write_bytes(response.content)
    return dest


def unzip_mmd_archive(zip_path: Path, dest_dir: Path) -> Path:
    """Extract mmd.zip into dest_dir (MMD + images/). Returns the .mmd path if found."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)

    mmd_files = sorted(dest_dir.rglob("*.mmd"))
    if not mmd_files:
        raise MathpixError(f"No .mmd file found after unzipping {zip_path.name}")
    return mmd_files[0]


def _escape(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _line_text(line: dict) -> str:
    text = line.get("text_display") or line.get("text") or ""
    return text if isinstance(text, str) else str(text)


def _region_summary(region: object) -> str:
    if not isinstance(region, dict):
        return "—"
    top = region.get("top")
    left = region.get("left")
    width = region.get("width")
    height = region.get("height")
    if None in (top, left, width, height):
        return _escape(json.dumps(region, ensure_ascii=False))
    return (
        f"left={left}, top={top}, width={width}, height={height}"
    )


def build_preview_html(
    lines_data: dict | list,
    *,
    mmd_href: str = "mmd/result.mmd",
    images_note: str = "",
) -> str:
    """Build a self-contained HTML inspector from Mathpix lines.json."""
    pages: list[dict]
    if isinstance(lines_data, dict):
        pages = lines_data.get("pages") or lines_data.get("data") or []
        if not pages and "lines" in lines_data:
            pages = [lines_data]
    elif isinstance(lines_data, list):
        pages = lines_data
    else:
        pages = []

    page_sections: list[str] = []
    nav_links: list[str] = []
    type_counts: dict[str, int] = {}

    for index, page in enumerate(pages, start=1):
        page_num = page.get("page") or index
        page_id = f"page-{page_num}"
        lines = page.get("lines") or []
        width = page.get("page_width") or page.get("width") or "?"
        height = page.get("page_height") or page.get("height") or "?"
        nav_links.append(
            f'<a href="#{page_id}">Page {_escape(page_num)} '
            f'<span class="badge">{len(lines)}</span></a>'
        )

        cards: list[str] = []
        for line in lines:
            line_type = (line.get("type") or "unknown").lower()
            subtype = line.get("subtype") or ""
            type_counts[line_type] = type_counts.get(line_type, 0) + 1
            color = TYPE_COLORS.get(line_type, "#64748b")
            conf = line.get("confidence")
            conf_rate = line.get("confidence_rate")
            conf_label = (
                f"{conf:.3f}" if isinstance(conf, (int, float)) else "—"
            )
            conf_rate_label = (
                f"{conf_rate:.3f}" if isinstance(conf_rate, (int, float)) else "—"
            )
            flags = []
            if line.get("is_handwritten"):
                flags.append("handwritten")
            if line.get("is_printed"):
                flags.append("printed")
            flag_html = ", ".join(flags) if flags else "—"
            text_body = _escape(_line_text(line)).replace("\n", "<br>")
            cards.append(
                f"""
<article class="card" style="border-left-color:{color}">
  <header>
    <span class="type" style="background:{color}">{_escape(line_type)}</span>
    {f'<span class="subtype">{_escape(subtype)}</span>' if subtype else ''}
    <span class="meta">conf {_escape(conf_label)} · rate {_escape(conf_rate_label)}</span>
  </header>
  <div class="text">{text_body or '<em>(empty)</em>'}</div>
  <footer>
    <span>{_escape(flag_html)}</span>
    <span>bbox: {_escape(_region_summary(line.get("region")))}</span>
    <span>id: {_escape(line.get("id") or "—")}</span>
  </footer>
</article>
"""
            )

        page_sections.append(
            f"""
<section class="page" id="{page_id}">
  <h2>Page {_escape(page_num)}
    <small>{_escape(width)}×{_escape(height)} px · {len(lines)} elements</small>
  </h2>
  <div class="cards">
    {''.join(cards) if cards else '<p class="empty">No lines on this page.</p>'}
  </div>
</section>
"""
        )

    legend = "".join(
        f'<span class="legend-item">'
        f'<i style="background:{TYPE_COLORS.get(t, "#64748b")}"></i>{_escape(t)} ({n})'
        f"</span>"
        for t, n in sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Mathpix OCR preview</title>
<style>
  :root {{
    --bg: #f4f6f8;
    --panel: #ffffff;
    --ink: #0f172a;
    --muted: #64748b;
    --line: #e2e8f0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    background: linear-gradient(160deg, #eef2ff 0%, var(--bg) 40%, #ecfeff 100%);
    color: var(--ink);
    line-height: 1.45;
  }}
  header.top {{
    position: sticky; top: 0; z-index: 10;
    background: rgba(255,255,255,0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
    padding: 1rem 1.25rem;
  }}
  header.top h1 {{ margin: 0 0 0.35rem; font-size: 1.25rem; }}
  header.top p {{ margin: 0; color: var(--muted); font-size: 0.9rem; }}
  header.top a {{ color: #1d4ed8; }}
  .nav {{
    display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.75rem;
  }}
  .nav a {{
    text-decoration: none; color: var(--ink);
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 6px; padding: 0.25rem 0.6rem; font-size: 0.85rem;
  }}
  .badge {{
    display: inline-block; min-width: 1.2rem; text-align: center;
    background: #e2e8f0; border-radius: 999px; padding: 0 0.35rem;
    font-size: 0.75rem; margin-left: 0.25rem;
  }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 0.65rem; margin-top: 0.75rem;
    font-size: 0.8rem; color: var(--muted);
  }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 0.35rem; }}
  .legend-item i {{
    width: 0.7rem; height: 0.7rem; border-radius: 2px; display: inline-block;
  }}
  main {{ max-width: 960px; margin: 0 auto; padding: 1.25rem; }}
  .page {{
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 10px; padding: 1rem 1.1rem; margin-bottom: 1.25rem;
  }}
  .page h2 {{ margin: 0 0 0.85rem; font-size: 1.1rem; }}
  .page h2 small {{ color: var(--muted); font-weight: 500; margin-left: 0.5rem; }}
  .cards {{ display: flex; flex-direction: column; gap: 0.65rem; }}
  .card {{
    background: #fafbfc; border: 1px solid var(--line);
    border-left: 4px solid #64748b; border-radius: 8px; padding: 0.65rem 0.8rem;
  }}
  .card header {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem;
    margin-bottom: 0.4rem; font-size: 0.8rem;
  }}
  .type {{
    color: #fff; border-radius: 4px; padding: 0.1rem 0.45rem;
    font-weight: 600; text-transform: uppercase; letter-spacing: 0.02em;
  }}
  .subtype {{
    background: #f1f5f9; border-radius: 4px; padding: 0.1rem 0.4rem;
    color: var(--muted);
  }}
  .meta {{ margin-left: auto; color: var(--muted); }}
  .text {{
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 0.86rem; white-space: pre-wrap; word-break: break-word;
  }}
  .card footer {{
    display: flex; flex-wrap: wrap; gap: 0.75rem; margin-top: 0.5rem;
    font-size: 0.75rem; color: var(--muted);
  }}
  .empty {{ color: var(--muted); }}
</style>
</head>
<body>
<header class="top">
  <h1>Mathpix OCR element preview</h1>
  <p>
    Structured lines from <code>lines.json</code>.
    MMD + images from <code>mmd.zip</code>:
    <a href="{_escape(mmd_href)}" target="_blank" rel="noopener">{_escape(mmd_href)}</a>
    {_escape(images_note)}
  </p>
  <nav class="nav">{''.join(nav_links) or '<span class="empty">No pages</span>'}</nav>
  <div class="legend">{legend or '<span class="empty">No element types</span>'}</div>
</header>
<main>
{''.join(page_sections) or '<p class="empty">No page data in lines.json.</p>'}
</main>
</body>
</html>
"""


def run(
    pdf_name: str | None = None,
    *,
    pdf_path: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    """OCR one PDF. CLI calls pass pdf_name; the API passes pdf_path and out_dir."""
    _load_env()
    app_id, app_key = _credentials()
    headers = _headers(app_id, app_key)
    if pdf_path is None:
        if not pdf_name:
            raise MathpixError("PDF path is required")
        pdf_path = resolve_pdf(pdf_name)
    else:
        pdf_path = validate_pdf(Path(pdf_path))

    if out_dir is None:
        out_dir = OUTPUT_DIR / pdf_path.stem.replace(" ", "_")
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Uploading {pdf_path.name} …", flush=True)
    pdf_id = upload_pdf(pdf_path, headers)
    print(f"pdf_id={pdf_id}", flush=True)

    print("Polling until completed …", flush=True)
    status_body = poll_until_done(pdf_id, headers)
    (out_dir / "status.json").write_text(
        json.dumps(status_body, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Waiting for mmd.zip conversion …", flush=True)
    conversion_body = poll_conversion(pdf_id, "mmd.zip", headers)
    (out_dir / "conversion_status.json").write_text(
        json.dumps(conversion_body, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Downloading lines.json and mmd.zip …", flush=True)
    lines_path = download_result(pdf_id, "lines.json", headers, out_dir / "lines.json")
    zip_path = download_result(pdf_id, "mmd.zip", headers, out_dir / "result.mmd.zip")

    mmd_dir = out_dir / "mmd"
    print(f"Unzipping {zip_path.name} → {mmd_dir}/ …", flush=True)
    mmd_path = unzip_mmd_archive(zip_path, mmd_dir)
    images_dir = mmd_dir / "images"
    image_count = (
        len([p for p in images_dir.iterdir() if p.is_file()])
        if images_dir.is_dir()
        else 0
    )
    mmd_href = mmd_path.relative_to(out_dir).as_posix()
    images_note = (
        f" · {image_count} image file(s) under {images_dir.relative_to(out_dir).as_posix()}/"
        if image_count
        else " · (no images/ folder or empty)"
    )

    lines_data = json.loads(lines_path.read_text(encoding="utf-8"))
    preview = build_preview_html(
        lines_data, mmd_href=mmd_href, images_note=images_note
    )
    preview_path = out_dir / "preview.html"
    preview_path.write_text(preview, encoding="utf-8")

    print(f"MMD: {mmd_path}", flush=True)
    print(f"Done. Open: {preview_path}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OCR a PDF from inputs/ with Mathpix and write a visual preview."
    )
    parser.add_argument(
        "pdf_name",
        help="PDF filename under inputs/ (e.g. Priyam_Class_10_Physics_test-1.pdf)",
    )
    args = parser.parse_args(argv)
    try:
        run(args.pdf_name)
    except MathpixError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except requests.RequestException as exc:
        print(f"error: network failure: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
