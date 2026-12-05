"""Render Mathpix MMD as a paper HTML preview for teacher review."""

from __future__ import annotations

import html
import re
from collections.abc import Callable

IMAGE_MD_RE = re.compile(
    r"!\[([^\]]*)\]\(([^)]+)\)",
    re.MULTILINE,
)
ITEMIZE_RE = re.compile(
    r"\\begin\{itemize\}(.*?)\\end\{itemize\}",
    re.DOTALL,
)
ITEM_RE = re.compile(
    r"\\item(?:\[([^\]]*)\])?\s*",
)


def build_paper_html(
    mmd_text: str,
    *,
    image_url: Callable[[str], str],
    title: str = "Student paper (Mathpix OCR)",
) -> str:
    """Turn Mathpix MMD into a readable HTML page with KaTeX and proxied images."""
    body = _mmd_to_html_body(mmd_text, image_url=image_url)
    title_safe = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title_safe}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"/>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {{
    delimiters: [
      {{left: '$$', right: '$$', display: true}},
      {{left: '\\\\[', right: '\\\\]', display: true}},
      {{left: '$', right: '$', display: false}},
      {{left: '\\\\(', right: '\\\\)', display: false}}
    ],
    throwOnError: false
  }})"></script>
<style>
  :root {{
    --bg: #f4f1ea;
    --paper: #fffef9;
    --ink: #1c1917;
    --muted: #78716c;
    --line: #e7e5e4;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    line-height: 1.55;
  }}
  header.banner {{
    position: sticky; top: 0; z-index: 5;
    background: rgba(255,254,249,.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
    padding: .85rem 1.25rem;
  }}
  header.banner h1 {{
    margin: 0;
    font-size: 1rem;
    font-weight: 650;
  }}
  header.banner p {{
    margin: .25rem 0 0;
    color: var(--muted);
    font-size: .8rem;
    font-family: ui-sans-serif, system-ui, sans-serif;
  }}
  main {{
    max-width: 760px;
    margin: 1.25rem auto 3rem;
    padding: 1.75rem 1.5rem 2.25rem;
    background: var(--paper);
    border: 1px solid var(--line);
    box-shadow: 0 10px 30px rgba(28,25,23,.06);
  }}
  .paper p {{ margin: .65rem 0; white-space: pre-wrap; }}
  .paper ul {{
    margin: .5rem 0 .85rem;
    padding-left: 0;
    list-style: none;
  }}
  .paper li {{
    margin: .55rem 0;
    padding-left: 2.4rem;
    position: relative;
  }}
  .paper li .mark {{
    position: absolute;
    left: 0;
    top: 0;
    min-width: 2rem;
    font-weight: 650;
    color: #44403c;
    font-family: ui-sans-serif, system-ui, sans-serif;
    font-size: .92em;
  }}
  .paper img {{
    display: block;
    max-width: 100%;
    height: auto;
    margin: .85rem 0;
    border: 1px solid var(--line);
    background: #fff;
  }}
  .paper .math-block {{
    overflow-x: auto;
    margin: .85rem 0;
  }}
  .katex-display {{ margin: .75rem 0; }}
</style>
</head>
<body>
<header class="banner">
  <h1>{title_safe}</h1>
  <p>Full OCR rendering from Mathpix MMD · diagrams stay in place with the written work</p>
</header>
<main class="paper">
{body}
</main>
</body>
</html>
"""


def _image_filename(raw_path: str) -> str:
    path = raw_path.strip().strip("\"'")
    name = path.split("?")[0].rstrip("/").split("/")[-1]
    return name


def _mmd_to_html_body(mmd_text: str, *, image_url: Callable[[str], str]) -> str:
    text = mmd_text.replace("\r\n", "\n")

    def replace_image(match: re.Match[str]) -> str:
        alt = html.escape(match.group(1) or "diagram")
        filename = _image_filename(match.group(2))
        if not filename:
            return ""
        src = html.escape(image_url(filename), quote=True)
        return f'<img src="{src}" alt="{alt}" loading="lazy"/>'

    text = IMAGE_MD_RE.sub(replace_image, text)

    def replace_itemize(match: re.Match[str]) -> str:
        inner = match.group(1)
        items: list[str] = []
        parts = ITEM_RE.split(inner)
        # ITEM_RE.split → [pre, mark1, body1, mark2, body2, ...]
        if len(parts) == 1:
            content = _escape_keep_math(parts[0].strip())
            return f"<p>{content}</p>" if content else ""
        # Drop leading preamble before first \item
        idx = 1
        while idx < len(parts):
            mark = (parts[idx] or "").strip()
            body = (parts[idx + 1] if idx + 1 < len(parts) else "").strip()
            idx += 2
            if not mark and not body:
                continue
            mark_html = f'<span class="mark">{html.escape(mark)}</span>' if mark else ""
            body_html = _escape_keep_math(body)
            items.append(f"<li>{mark_html}{body_html}</li>")
        return "<ul>\n" + "\n".join(items) + "\n</ul>" if items else ""

    # Repeat until nested itemize settle (shallow nesting is common in papers).
    for _ in range(4):
        updated = ITEMIZE_RE.sub(replace_itemize, text)
        if updated == text:
            break
        text = updated

    # Display math blocks already use \[ \]; protect paragraphs around remaining text.
    chunks = re.split(r"(<ul>[\s\S]*?</ul>|<img\b[^>]*>)", text)
    rendered: list[str] = []
    for chunk in chunks:
        if not chunk:
            continue
        if chunk.startswith("<ul>") or chunk.startswith("<img"):
            rendered.append(chunk)
            continue
        paragraph = _escape_keep_math(chunk.strip())
        if paragraph:
            rendered.append(f"<p>{paragraph}</p>")
    return "\n".join(rendered)


def _escape_keep_math(text: str) -> str:
    """Escape HTML but keep KaTeX delimiters intact."""
    if not text:
        return ""
    # Split on math spans so we only escape outside them.
    pattern = re.compile(
        r"(\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|\$[^\$\n]+\$)"
    )
    parts = pattern.split(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("\\[") or part.startswith("\\(") or part.startswith("$"):
            out.append(f'<span class="math-block">{part}</span>' if part.startswith("\\[") or part.startswith("$$") else part)
        else:
            # Preserve intentional line breaks from OCR.
            escaped = html.escape(part)
            escaped = escaped.replace("\n\n", "</p><p>").replace("\n", "<br/>")
            out.append(escaped)
    return "".join(out)
