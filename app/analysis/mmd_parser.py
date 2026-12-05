"""Stage A0: Structured MMD parser, Unicode/identifier normalizer, and document reconstructor.

Treats Mathpix MMD + lines.json as structured document evidence rather than flat text.
- Recursive-descent parsing of nested LaTeX tabular, itemize, enumerate, headings,
  math spans, and image references (no fragile regex-only parsing of nested structures).
- Math-safe Unicode normalization (fixes full-width punctuation without corrupting
  equations, units, chemical formulas, superscripts/subscripts, or operators).
- Canonical image reference resolution (maps Mathpix CDN URLs and local paths to
  verified filenames, page numbers, bounding boxes, and typed image assets).
- Non-destructive: raw OCR text, line IDs, bounding boxes, and confidence metadata
  are always preserved verbatim.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from app.analysis.schemas_v4 import (
    AssetRole,
    BoundingBox,
    DocumentBlock,
    DocumentType,
    NormalizedDocument,
    PageDimension,
    TypedImageAsset,
)

# Safety limits against malformed / oversized inputs.
MAX_MMD_CHARS = 500_000
MAX_LATEX_NESTING = 16

# Full-width punctuation map applied strictly OUTSIDE math spans.
_FULLWIDTH_MAP = str.maketrans(
    {
        "\uff08": "(",
        "\uff09": ")",
        "\uff3b": "[",
        "\uff3d": "]",
        "\uff0c": ",",
        "\uff0e": ".",
        "\uff1a": ":",
        "\uff1b": ";",
        "\uff1f": "?",
        "\uff01": "!",
        "\uff07": "'",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\uff0d": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u3000": " ",
    }
)

_MATH_SPAN_RE = re.compile(
    r"(\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|\$[^\$\n]+\$)"
)

_IMAGE_MD_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

# Mathpix cropped local filename: <id>-<page>_<h>_<w>_<y>_<x>.<ext>
_MATHPIX_LOCAL_CROP_RE = re.compile(
    r"^(?P<doc>[A-Za-z0-9-]+)-(?P<page>\d+)_(?P<h>\d+)_(?P<w>\d+)_(?P<y>\d+)_(?P<x>\d+)\.(?P<ext>jpg|jpeg|png|webp|gif)$",
    re.IGNORECASE,
)

# Mathpix CDN URL: https://cdn.mathpix.com/cropped/<id>-<page>.jpg?height=H&width=W&top_left_y=Y&top_left_x=X
_MATHPIX_CDN_PATH_RE = re.compile(
    r"/cropped/(?P<doc>[A-Za-z0-9-]+)-(?P<page>\d+)\.(?P<ext>jpg|jpeg|png|webp|gif)$",
    re.IGNORECASE,
)

_ROMAN_LOWER = {
    "i",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",
    "xi",
    "xii",
    "xiii",
    "xiv",
    "xv",
}

_SECTION_RE = re.compile(
    r"^\s*(?:section|part|group)\s*[-:.]?\s*([A-Za-z0-9IVX]+)\b",
    re.IGNORECASE,
)

_PARENT_Q_RE = re.compile(
    r"^\s*(?:question|q\.?|ques\.?|ans(?:wer)?\.?)\s*[-:.]?\s*(\d{1,3})\s*(?:[).:\]]\s*|$)",
    re.IGNORECASE,
)

_BARE_NUMBER_RE = re.compile(r"^\s*(\d{1,3})\s*[).:\]]\s*")
_ROMAN_SUB_RE = re.compile(
    r"^\s*\(?\s*(x{0,1}(?:ix|iv|v?i{0,3}))\s*[).:\]]?\s*$",
    re.IGNORECASE,
)
_ROMAN_PREFIX_RE = re.compile(
    r"^\s*\(?\s*(xiii|xii|xi|viii|vii|vi|iv|ix|iii|ii|i|v|x)\s*[).:\]]\s+",
    re.IGNORECASE,
)
_ALPHA_SUB_RE = re.compile(r"^\s*\(?\s*([a-h])\s*[).:\]]\s*", re.IGNORECASE)
_COMPOUND_Q_RE = re.compile(
    r"^\s*(?:(?:question|q\.?|ques\.?|ans(?:wer)?\.?)\s*[-:.]?\s*)?(\d{1,3})\s*(?:[).:\-]\s*|\s*)\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x|[a-h])\s*[).:\]]?(?:\s*\(?\s*(iii|ii|i|iv|v|[a-h])\s*[).:\]]?)?\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Unicode & Identifier Normalization
# ---------------------------------------------------------------------------


def normalize_unicode_preserving_math(text: str) -> str:
    """Normalize full-width punctuation and whitespace while protecting math spans."""
    if not text:
        return ""
    parts = _MATH_SPAN_RE.split(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        if (
            part.startswith("\\(")
            or part.startswith("\\[")
            or part.startswith("$")
        ):
            out.append(part)
            continue
        # NFC preserves composed characters without decomposing superscripts/symbols like °.
        norm = unicodedata.normalize("NFC", part)
        norm = norm.translate(_FULLWIDTH_MAP)
        # Collapse horizontal runs of spaces/tabs, preserve newlines.
        norm = re.sub(r"[ \t]+", " ", norm)
        out.append(norm)
    return "".join(out).strip()


def extract_math_expressions(text: str) -> list[str]:
    """Return ordered unique LaTeX math spans from text."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in _MATH_SPAN_RE.finditer(text):
        expr = match.group(0).strip()
        if expr and expr not in seen:
            seen.add(expr)
            found.append(expr)
    return found


def clean_multiline_identifier(raw: str) -> str:
    """Collapse multiline table-cell identifiers like 'Q\\n4' -> 'Q4'."""
    norm = normalize_unicode_preserving_math(raw)
    # Remove LaTeX line breaks inside identifier cells.
    norm = norm.replace("\\\\", " ")
    norm = re.sub(r"\s+", " ", norm).strip()
    # Collapse 'Q 4' -> 'Q4', 'Question - 1' -> 'Question-1'
    norm = re.sub(r"^(Q)\s+(\d+)\b", r"\1\2", norm, flags=re.IGNORECASE)
    return norm


@dataclass
class ParsedIdentifier:
    raw_label: str
    section_id: str | None = None
    parent_id: str | None = None
    sub_id: str | None = None
    sub_sub_id: str | None = None
    canonical_id: str = ""
    kind: str = "unknown"  # section | parent | sub | compound | unknown


_SECTION_META_HINT_RE = re.compile(
    r"(?:^\s*[-:(\[]|\b(?:marks?|each|attempt|answer|mcq|multiple\s+choice|objective|subjective|compulsory|optional|choose|short|long|case|very\s+short|numerical)\b)",
    re.IGNORECASE,
)

_MARKS_EACH_HDR_RE = re.compile(
    r"(?:\(\s*|\[\s*|\b)(\d+(?:\.\d+)?)\s*marks?\s*(?:each|per\s+question)\s*[\)\]]?",
    re.IGNORECASE,
)
_SECTION_TOTAL_MARKS_RE = re.compile(
    r"(?:\(\s*|\[\s*)(?:total\s*)?(\d+(?:\.\d+)?)\s*marks?\s*[\)\]]",
    re.IGNORECASE,
)
_ATTEMPT_ANY_RE = re.compile(
    r"\b(?:attempt|answer)\s+any\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)
_WORD_TO_INT = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_CONTINUATION_HEADER_RE = re.compile(
    r"(?:vidyasagar\s+shishu\s+niketan|higher\s+secondary\s+english\s+medium|under\s+the\s+society\s+for|"
    r"signature\s+of\s+invigilator|sheet\s+no\.?|do\s+not\s+write\s+here|"
    r"\bname\s*[.:_]{2,}|\bname\b.*\broll\s*no\.?|\broll\s*no\.?\s*[.:_]*\s*(?:\d|$)|"
    r"\bclass\b.*\bsec\b|\bsubject\s*[.:_-]*\s*[a-z]+.*?\bpaper\b|"
    r"\bexamination\s+20\s*\d{2}|\bpre-?annual\s+examination\b|\bannual\s+examination\b|\bunit\s+test\b.*\bdate\b)",
    re.IGNORECASE,
)


def is_continuation_cover_sheet_line(text: str) -> bool:
    """Return True when a line is a repeated printed answer-sheet cover/continuation header."""
    cleaned = normalize_unicode_preserving_math(text or "").strip()
    if not cleaned:
        return False
    if _CONTINUATION_HEADER_RE.search(cleaned):
        return True
    low = cleaned.lower()
    tokens = ("examination", "class", "sec", "roll no", "subject", "paper", "date", "invigilator", "school")
    hits = sum(1 for tok in tokens if tok in low)
    return hits >= 3


def parse_section_header_metadata(raw_text: str) -> dict[str, Any]:
    """Extract structured section metadata (ID, title, marks_per_question, attempt rules, type hint)."""
    cleaned = normalize_unicode_preserving_math(raw_text or "").strip()
    m = _SECTION_RE.match(cleaned)
    sec_id = m.group(1).upper() if m else ""
    tail = cleaned[m.end() :].strip(" -:.") if m else cleaned

    marks_per_question: float | None = None
    m_each = _MARKS_EACH_HDR_RE.search(cleaned)
    if m_each:
        try:
            marks_per_question = float(m_each.group(1))
        except ValueError:
            marks_per_question = None

    declared_section_marks: float | None = None
    if marks_per_question is None:
        m_tot = _SECTION_TOTAL_MARKS_RE.search(cleaned)
        if m_tot:
            try:
                declared_section_marks = float(m_tot.group(1))
            except ValueError:
                declared_section_marks = None

    required_attempt_count: int | None = None
    m_att = _ATTEMPT_ANY_RE.search(cleaned)
    if m_att:
        raw_n = m_att.group(1).lower()
        required_attempt_count = _WORD_TO_INT.get(raw_n) or (int(raw_n) if raw_n.isdigit() else None)

    low = cleaned.lower()
    qtype_hint = "unknown"
    if any(k in low for k in ("mcq", "multiple choice", "choose the correct", "objective")):
        qtype_hint = "mcq"
    elif "numerical" in low:
        qtype_hint = "numerical"
    elif "long answer" in low:
        qtype_hint = "long_answer"
    elif "short answer" in low:
        qtype_hint = "short_answer"
    elif "subjective" in low:
        qtype_hint = "subjective"

    return {
        "section_id": sec_id,
        "original_section_label": cleaned,
        "normalized_section_label": f"Section {sec_id}" if sec_id else cleaned,
        "title": tail,
        "marks_per_question": marks_per_question,
        "declared_section_marks": declared_section_marks,
        "required_attempt_count": required_attempt_count,
        "question_type_hint": qtype_hint,
    }


def parse_identifier(
    raw_label: str,
    *,
    active_section: str | None = None,
    active_parent: str | None = None,
) -> ParsedIdentifier:
    """Parse any question/subquestion label into structured canonical form.

    Handles: Question-1, Question 1, Q1, Q1), Q1., 1), Q7）, a）, (a), i), iii),
    \\item[Q4)], Q\\n4, 1) i), 3.a.i, Section A, Section - A (3 marks each), etc.
    """
    cleaned = clean_multiline_identifier(raw_label)
    # Strip leading \item[...] wrapper if present.
    item_match = re.match(r"^\\item\s*\[([^\]]+)\]", cleaned)
    if item_match:
        cleaned = clean_multiline_identifier(item_match.group(1))

    if not cleaned:
        return ParsedIdentifier(raw_label=raw_label)

    # Check Section header (supports inline marks/titles like "Section - A (3 marks each)")
    sec_m = _SECTION_RE.match(cleaned)
    if sec_m and len(cleaned) <= 140:
        tail = cleaned[sec_m.end() :].strip()
        if not tail or len(tail) <= 24 or _SECTION_META_HINT_RE.search(tail):
            sec = sec_m.group(1).upper()
            return ParsedIdentifier(
                raw_label=raw_label,
                section_id=sec,
                canonical_id=f"S{sec}",
                kind="section",
            )

    # Check compound label like "1) i)", "1.i", "5(a)", "3.a.i", "Q6(b)"
    comp_m = re.match(
        r"^(?:(?:question|q\.?|ques\.?|ans(?:wer)?\.?)\s*[-:.]?\s*)?"
        r"(\d{1,3})\s*(?:[).:\-]\s*|\(\s*|\s+)"
        r"\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x|[a-h])\s*[).:\]]?"
        r"(?:\s*[.(:\-]?\s*\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x|[a-h])\s*[).:\]]?)?\s*$",
        cleaned,
        re.IGNORECASE,
    )
    if comp_m:
        parent = comp_m.group(1)
        sub = comp_m.group(2).lower()
        sub_sub = comp_m.group(3).lower() if comp_m.group(3) else None
        parts = [parent, sub] + ([sub_sub] if sub_sub else [])
        canon = ".".join(parts)
        if active_section:
            canon = f"{active_section}.{canon}"
        return ParsedIdentifier(
            raw_label=raw_label,
            section_id=active_section,
            parent_id=parent,
            sub_id=sub,
            sub_sub_id=sub_sub,
            canonical_id=canon,
            kind="compound",
        )

    # Check explicit parent question label: "Question-1", "Q2", "Q4)", "Q7)"
    pq_m = re.match(
        r"^(?:question|q\.?|ques\.?|ans(?:wer)?\.?)\s*[-:.]?\s*(\d{1,3})\s*[).:\]]*\s*$",
        cleaned,
        re.IGNORECASE,
    )
    if pq_m:
        parent = pq_m.group(1)
        canon = f"{active_section}.{parent}" if active_section else parent
        return ParsedIdentifier(
            raw_label=raw_label,
            section_id=active_section,
            parent_id=parent,
            canonical_id=canon,
            kind="parent",
        )

    # Check bare number cell like "1", "2)", "3."
    bn_m = re.match(r"^(\d{1,3})\s*[).:\]]*\s*$", cleaned)
    if bn_m:
        parent = bn_m.group(1)
        canon = f"{active_section}.{parent}" if active_section else parent
        return ParsedIdentifier(
            raw_label=raw_label,
            section_id=active_section,
            parent_id=parent,
            canonical_id=canon,
            kind="parent",
        )

    # Check Roman numeral subquestion: "i", "ii)", "(iii)", "iv"
    rom_m = re.match(
        r"^\(?\s*(viii|vii|vi|iv|ix|iii|ii|i|v|x|xi|xii)\s*[).:\]]*\s*$",
        cleaned,
        re.IGNORECASE,
    )
    if rom_m:
        sub = rom_m.group(1).lower()
        if active_parent:
            base = f"{active_parent}.{sub}"
            canon = f"{active_section}.{base}" if active_section else base
        else:
            canon = sub
        return ParsedIdentifier(
            raw_label=raw_label,
            section_id=active_section,
            parent_id=active_parent,
            sub_id=sub,
            canonical_id=canon,
            kind="sub",
        )

    # Check alphabetic subquestion: "a)", "(b)", "a", "b."
    alpha_m = re.match(r"^\(?\s*([a-h])\s*[).:\]]*\s*$", cleaned, re.IGNORECASE)
    if alpha_m:
        sub = alpha_m.group(1).lower()
        if active_parent:
            base = f"{active_parent}.{sub}"
            canon = f"{active_section}.{base}" if active_section else base
        else:
            canon = sub
        return ParsedIdentifier(
            raw_label=raw_label,
            section_id=active_section,
            parent_id=active_parent,
            sub_id=sub,
            canonical_id=canon,
            kind="sub",
        )

    return ParsedIdentifier(raw_label=raw_label)


# ---------------------------------------------------------------------------
# Image Reference Canonicalization (Mathpix CDN + Local)
# ---------------------------------------------------------------------------


@dataclass
class ParsedImageRef:
    raw_ref: str
    canonical_name: str
    page_number: int | None = None
    bounding_box: BoundingBox | None = None


def parse_image_reference(raw_ref: str) -> ParsedImageRef:
    """Resolve Mathpix CDN URLs or relative paths into a canonical filename + bbox.

    Verified Mathpix convention (from lines.json & mmd.zip):
      CDN:   https://cdn.mathpix.com/cropped/<doc>-<page>.jpg?height=H&width=W&top_left_y=Y&top_left_x=X
      Local: ./images/<doc>-<page>_<H>_<W>_<Y>_<X>.jpg
    Never makes network requests.
    """
    cleaned = raw_ref.strip().strip("\"'")
    # Unescape LaTeX \& inside URLs.
    unescaped = cleaned.replace("\\&", "&")

    # 1. Try Mathpix CDN URL
    if unescaped.startswith("http://") or unescaped.startswith("https://"):
        parsed = urlparse(unescaped)
        path_m = _MATHPIX_CDN_PATH_RE.search(parsed.path)
        if path_m:
            doc = path_m.group("doc")
            page = int(path_m.group("page"))
            ext = path_m.group("ext").lower()
            qs = parse_qs(parsed.query)
            try:
                h = int(qs["height"][0])
                w = int(qs["width"][0])
                y = int(qs["top_left_y"][0])
                x = int(qs["top_left_x"][0])
                canonical = f"{doc}-{page}_{h}_{w}_{y}_{x}.{ext}"
                return ParsedImageRef(
                    raw_ref=raw_ref,
                    canonical_name=canonical,
                    page_number=page,
                    bounding_box=BoundingBox(
                        top_left_x=float(x),
                        top_left_y=float(y),
                        width=float(w),
                        height=float(h),
                    ),
                )
            except (KeyError, ValueError, IndexError):
                fallback_name = Path(parsed.path).name
                return ParsedImageRef(
                    raw_ref=raw_ref,
                    canonical_name=fallback_name,
                    page_number=page,
                )
        # Non-Mathpix URL: extract basename safely without fetching.
        base = Path(parsed.path).name or hashlib.sha1(unescaped.encode()).hexdigest()[:12]
        return ParsedImageRef(raw_ref=raw_ref, canonical_name=base)

    # 2. Local filename or ./images/<name>
    name = Path(unescaped.split("?", 1)[0]).name
    local_m = _MATHPIX_LOCAL_CROP_RE.match(name)
    if local_m:
        page = int(local_m.group("page"))
        h = int(local_m.group("h"))
        w = int(local_m.group("w"))
        y = int(local_m.group("y"))
        x = int(local_m.group("x"))
        return ParsedImageRef(
            raw_ref=raw_ref,
            canonical_name=name,
            page_number=page,
            bounding_box=BoundingBox(
                top_left_x=float(x),
                top_left_y=float(y),
                width=float(w),
                height=float(h),
            ),
        )
    return ParsedImageRef(raw_ref=raw_ref, canonical_name=name)


# ---------------------------------------------------------------------------
# Recursive-Descent Structured MMD / LaTeX AST Parser
# ---------------------------------------------------------------------------


@dataclass
class ASTNode:
    kind: str  # document | heading | table | row | cell | list | list_item | paragraph
    text: str = ""
    label: str = ""
    env: str = ""
    children: list["ASTNode"] = field(default_factory=list)
    image_refs: list[ParsedImageRef] = field(default_factory=list)


def _find_matching_end(text: str, start_idx: int, env_name: str, *, depth: int = 0) -> tuple[int, int]:
    """Find matching \\end{env_name} respecting nested \\begin{env_name} blocks."""
    if depth > MAX_LATEX_NESTING:
        return len(text), len(text)
    begin_tok = f"\\begin{{{env_name}}}"
    end_tok = f"\\end{{{env_name}}}"
    nesting = 1
    pos = start_idx
    n = len(text)
    while pos < n:
        next_begin = text.find(begin_tok, pos)
        next_end = text.find(end_tok, pos)
        if next_end == -1:
            return n, n
        if next_begin != -1 and next_begin < next_end:
            nesting += 1
            pos = next_begin + len(begin_tok)
        else:
            nesting -= 1
            if nesting == 0:
                return next_end, next_end + len(end_tok)
            pos = next_end + len(end_tok)
    return n, n


def _skip_tabular_header(body: str) -> str:
    """Strip optional [t]/[b]/[c] and mandatory {colspec} right after \\begin{tabular}."""
    idx = 0
    n = len(body)
    while idx < n and body[idx].isspace():
        idx += 1
    if idx < n and body[idx] == "[":
        close = body.find("]", idx)
        if close != -1:
            idx = close + 1
    while idx < n and body[idx].isspace():
        idx += 1
    if idx < n and body[idx] == "{":
        depth = 0
        while idx < n:
            if body[idx] == "{":
                depth += 1
            elif body[idx] == "}":
                depth -= 1
                if depth == 0:
                    idx += 1
                    break
            idx += 1
    return body[idx:]


def _split_top_level(text: str, delimiter: str) -> list[str]:
    """Split text on `delimiter` ONLY at nesting depth 0 (outside \\begin..\\end, braces, math)."""
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    env_depth = 0
    brace_depth = 0
    in_inline_paren_math = False
    in_inline_bracket_math = False
    in_dollar_math = False
    delim_len = len(delimiter)

    while i < n:
        # Track LaTeX environments
        if text.startswith("\\begin{", i):
            close = text.find("}", i + 7)
            if close != -1:
                env_depth += 1
                buf.append(text[i : close + 1])
                i = close + 1
                continue
        if text.startswith("\\end{", i):
            close = text.find("}", i + 5)
            if close != -1:
                env_depth = max(0, env_depth - 1)
                buf.append(text[i : close + 1])
                i = close + 1
                continue

        # Track math spans
        if not in_inline_bracket_math and not in_dollar_math:
            if text.startswith("\\(", i):
                in_inline_paren_math = True
                buf.append("\\(")
                i += 2
                continue
            if in_inline_paren_math and text.startswith("\\)", i):
                in_inline_paren_math = False
                buf.append("\\)")
                i += 2
                continue
        if not in_inline_paren_math and not in_dollar_math:
            if text.startswith("\\[", i):
                in_inline_bracket_math = True
                buf.append("\\[")
                i += 2
                continue
            if in_inline_bracket_math and text.startswith("\\]", i):
                in_inline_bracket_math = False
                buf.append("\\]")
                i += 2
                continue
        if not in_inline_paren_math and not in_inline_bracket_math and text[i] == "$":
            if i == 0 or text[i - 1] != "\\":
                in_dollar_math = not in_dollar_math
                buf.append("$")
                i += 1
                continue

        # Escaped characters like \& or \\ (note: delimiter itself may be \\!)
        if delimiter != "\\\\" and text[i] == "\\" and i + 1 < n and text[i + 1] == "&":
            buf.append("\\&")
            i += 2
            continue

        # Track curly braces at top level outside math
        if env_depth == 0 and not (in_inline_paren_math or in_inline_bracket_math or in_dollar_math):
            if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
                brace_depth += 1
                buf.append("{")
                i += 1
                continue
            if text[i] == "}" and (i == 0 or text[i - 1] != "\\"):
                brace_depth = max(0, brace_depth - 1)
                buf.append("}")
                i += 1
                continue

        # Check top-level delimiter match
        if (
            env_depth == 0
            and brace_depth == 0
            and not in_inline_paren_math
            and not in_inline_bracket_math
            and not in_dollar_math
            and text.startswith(delimiter, i)
        ):
            parts.append("".join(buf))
            buf = []
            i += delim_len
            continue

        buf.append(text[i])
        i += 1

    parts.append("".join(buf))
    return parts


def _extract_images_from_text(text: str) -> list[ParsedImageRef]:
    return [parse_image_reference(m.group(2)) for m in _IMAGE_MD_RE.finditer(text)]


def _replace_images_with_tags(text: str) -> tuple[str, list[ParsedImageRef]]:
    refs: list[ParsedImageRef] = []

    def _repl(match: re.Match[str]) -> str:
        parsed = parse_image_reference(match.group(2))
        refs.append(parsed)
        return f" [[IMAGE:{parsed.canonical_name}]] "

    tagged = _IMAGE_MD_RE.sub(_repl, text)
    return tagged, refs


def _parse_tabular_body(body: str, warnings: list[str], *, depth: int) -> ASTNode:
    """Parse a LaTeX tabular body into TableNode -> RowNode -> CellNode."""
    content = _skip_tabular_header(body).strip()
    raw_rows = _split_top_level(content, "\\\\")
    table_node = ASTNode(kind="table", env="tabular")
    for raw_row in raw_rows:
        cleaned_row = re.sub(r"\\hline\b", "", raw_row).strip()
        if not cleaned_row:
            continue
        raw_cells = _split_top_level(cleaned_row, "&")
        row_node = ASTNode(kind="row")
        for raw_cell in raw_cells:
            cell_text = raw_cell.strip()
            cell_node = ASTNode(kind="cell", text=cell_text)
            cell_node.children = _parse_fragment(cell_text, warnings, depth=depth + 1)
            cell_node.image_refs = _extract_images_from_text(cell_text)
            row_node.children.append(cell_node)
        table_node.children.append(row_node)
    return table_node


def _parse_list_body(body: str, env: str, warnings: list[str], *, depth: int) -> ASTNode:
    """Parse \\begin{itemize}/\\begin{enumerate} body into ListNode -> ListItemNode."""
    list_node = ASTNode(kind="list", env=env)
    # Split on top-level \item
    item_re = re.compile(r"\\item(?:\s*\[([^\]]*)\])?")
    # Find \item positions at nesting depth 0
    positions: list[tuple[int, int, str]] = []
    i = 0
    n = len(body)
    env_depth = 0
    while i < n:
        if body.startswith("\\begin{", i):
            close = body.find("}", i + 7)
            if close != -1:
                env_depth += 1
                i = close + 1
                continue
        if body.startswith("\\end{", i):
            close = body.find("}", i + 5)
            if close != -1:
                env_depth = max(0, env_depth - 1)
                i = close + 1
                continue
        if env_depth == 0 and body.startswith("\\item", i):
            m = item_re.match(body, i)
            if m:
                positions.append((m.start(), m.end(), (m.group(1) or "").strip()))
                i = m.end()
                continue
        i += 1

    if not positions:
        text = body.strip()
        if text:
            item = ASTNode(kind="list_item", label="", text=text)
            item.children = _parse_fragment(text, warnings, depth=depth + 1)
            item.image_refs = _extract_images_from_text(text)
            list_node.children.append(item)
        return list_node

    for idx, (_start, end, label) in enumerate(positions):
        next_start = positions[idx + 1][0] if idx + 1 < len(positions) else len(body)
        chunk = body[end:next_start].strip()
        item = ASTNode(kind="list_item", label=label, text=chunk)
        item.children = _parse_fragment(chunk, warnings, depth=depth + 1)
        item.image_refs = _extract_images_from_text(chunk)
        list_node.children.append(item)
    return list_node


def _parse_fragment(text: str, warnings: list[str], *, depth: int = 0) -> list[ASTNode]:
    """Parse an MMD fragment into structured AST nodes."""
    if not text or not text.strip():
        return []
    if depth > MAX_LATEX_NESTING:
        warnings.append(f"Exceeded max LaTeX nesting depth ({MAX_LATEX_NESTING}); kept raw text.")
        return [
            ASTNode(
                kind="paragraph",
                text=text.strip(),
                image_refs=_extract_images_from_text(text),
            )
        ]

    nodes: list[ASTNode] = []
    pos = 0
    n = len(text)
    env_pat = re.compile(r"\\begin\{(tabular|itemize|enumerate)\}")
    sec_pat = re.compile(r"\\(?:sub)?section\*?\{([^}]*)\}")

    while pos < n:
        env_m = env_pat.search(text, pos)
        sec_m = sec_pat.search(text, pos)

        candidates: list[tuple[int, str, re.Match[str]]] = []
        if env_m:
            candidates.append((env_m.start(), "env", env_m))
        if sec_m:
            candidates.append((sec_m.start(), "sec", sec_m))

        if not candidates:
            tail = text[pos:].strip()
            if tail:
                _append_paragraphs(nodes, tail)
            break

        candidates.sort(key=lambda c: c[0])
        match_start, kind, match = candidates[0]

        if match_start > pos:
            lead = text[pos:match_start].strip()
            if lead:
                _append_paragraphs(nodes, lead)

        if kind == "sec":
            heading_text = match.group(1).strip()
            nodes.append(ASTNode(kind="heading", text=heading_text))
            pos = match.end()
            continue

        env_name = match.group(1)
        body_start = match.end()
        end_start, end_after = _find_matching_end(text, body_start, env_name, depth=depth)
        if end_start == n and end_after == n:
            warnings.append(f"Unclosed \\begin{{{env_name}}} environment; parsed until EOF.")
        body = text[body_start:end_start]
        if env_name == "tabular":
            nodes.append(_parse_tabular_body(body, warnings, depth=depth + 1))
        else:
            nodes.append(_parse_list_body(body, env_name, warnings, depth=depth + 1))
        pos = end_after

    return nodes


def _append_paragraphs(nodes: list[ASTNode], chunk: str) -> None:
    """Split raw text chunk by blank lines (preserving lines inside a paragraph)."""
    for para in re.split(r"\n\s*\n", chunk):
        cleaned = para.strip()
        if not cleaned:
            continue
        nodes.append(
            ASTNode(
                kind="paragraph",
                text=cleaned,
                image_refs=_extract_images_from_text(cleaned),
            )
        )


def parse_mmd_ast(mmd_text: str) -> tuple[ASTNode, list[str]]:
    """Parse raw Mathpix MMD into a structured AST without losing content."""
    warnings: list[str] = []
    if len(mmd_text) > MAX_MMD_CHARS:
        warnings.append(
            f"MMD input length ({len(mmd_text)}) exceeded safety limit ({MAX_MMD_CHARS}); truncated."
        )
        mmd_text = mmd_text[:MAX_MMD_CHARS]
    root = ASTNode(kind="document")
    root.children = _parse_fragment(mmd_text.replace("\r\n", "\n"), warnings, depth=0)
    return root, warnings


def flatten_ast_text(node: ASTNode) -> str:
    """Render an AST subtree back to clean readable text (preserving images as tags & line breaks)."""
    if node.kind == "heading":
        return node.text.strip()
    if node.kind == "paragraph":
        tagged, _ = _replace_images_with_tags(node.text)
        return tagged.strip()
    if node.kind == "list_item":
        prefix = f"{node.label} " if node.label else ""
        if node.children:
            inner = "\n".join(flatten_ast_text(c) for c in node.children if flatten_ast_text(c))
        else:
            inner, _ = _replace_images_with_tags(node.text)
        return f"{prefix}{inner}".strip()
    if node.kind == "list":
        return "\n".join(flatten_ast_text(item) for item in node.children if flatten_ast_text(item))
    if node.kind == "cell":
        if node.children:
            return "\n".join(flatten_ast_text(c) for c in node.children if flatten_ast_text(c))
        tagged, _ = _replace_images_with_tags(node.text)
        return tagged.strip()
    if node.kind == "row":
        return " | ".join(flatten_ast_text(c) for c in node.children)
    if node.kind == "table":
        # Single-column nested tabular: join rows with newline cleanly!
        if all(len(r.children) <= 1 for r in node.children):
            return "\n".join(
                flatten_ast_text(r.children[0])
                for r in node.children
                if r.children and flatten_ast_text(r.children[0])
            )
        return "\n".join(flatten_ast_text(r) for r in node.children)
    return "\n".join(flatten_ast_text(c) for c in node.children if flatten_ast_text(c))


def collect_ast_images(node: ASTNode) -> list[ParsedImageRef]:
    """Collect ordered unique image references from an AST subtree."""
    out: list[ParsedImageRef] = []
    seen: set[str] = set()

    def _walk(cur: ASTNode) -> None:
        for ref in cur.image_refs:
            if ref.canonical_name not in seen:
                seen.add(ref.canonical_name)
                out.append(ref)
        for child in cur.children:
            _walk(child)

    _walk(node)
    return out


# ---------------------------------------------------------------------------
# Stage A0 — Document Reconstruction (combining MMD AST + lines.json + images)
# ---------------------------------------------------------------------------


def _extract_pages_from_lines(lines_data: dict | list | None) -> list[dict[str, Any]]:
    if isinstance(lines_data, dict):
        pages = lines_data.get("pages") or lines_data.get("data") or []
        if not pages and "lines" in lines_data:
            pages = [lines_data]
        return list(pages)
    if isinstance(lines_data, list):
        return list(lines_data)
    return []


def _bbox_from_region(region: dict[str, Any] | None, cnt: Any = None) -> BoundingBox | None:
    if not isinstance(region, dict):
        return None
    x = region.get("top_left_x")
    if x is None:
        x = region.get("left")
    y = region.get("top_left_y")
    if y is None:
        y = region.get("top")
    w = region.get("width")
    h = region.get("height")
    if None in (x, y, w, h):
        return None
    poly = None
    if isinstance(cnt, list) and cnt and isinstance(cnt[0], list):
        try:
            poly = [[float(pt[0]), float(pt[1])] for pt in cnt if len(pt) >= 2]
        except (TypeError, ValueError):
            poly = None
    return BoundingBox(
        top_left_x=float(x),
        top_left_y=float(y),
        width=float(w),
        height=float(h),
        polygon=poly,
    )


def _norm_match_key(text: str) -> str:
    """Loose alphanumeric fingerprint for matching MMD blocks to lines.json lines."""
    cleaned = _IMAGE_MD_RE.sub("", text)
    cleaned = re.sub(r"\[\[IMAGE:[^\]]+\]\]", "", cleaned)
    cleaned = normalize_unicode_preserving_math(cleaned).lower()
    cleaned = re.sub(r"[^a-z0-9]+", "", cleaned)
    return cleaned


class _LineIndex:
    """Index over Mathpix lines.json to attach line IDs, page numbers, bboxes, and confidence."""

    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self.lines: list[dict[str, Any]] = []
        self.by_image_name: dict[str, list[dict[str, Any]]] = {}
        self.cursor = 0

        for idx, page in enumerate(pages, start=1):
            page_num = int(page.get("page") or idx)
            for l_idx, line in enumerate(page.get("lines") or []):
                text = line.get("text") or line.get("text_display") or ""
                text_disp = line.get("text_display") or text
                line_id = str(line.get("id") or line.get("line_id") or f"p{page_num}-l{l_idx}")
                bbox = _bbox_from_region(line.get("region"), line.get("cnt"))
                imgs = _extract_images_from_text(str(text_disp))
                entry = {
                    "id": line_id,
                    "page": page_num,
                    "type": (line.get("type") or "").lower(),
                    "subtype": line.get("subtype"),
                    "text": str(text),
                    "text_display": str(text_disp),
                    "fp": _norm_match_key(str(text) or str(text_disp)),
                    "bbox": bbox,
                    "confidence": line.get("confidence"),
                    "text_confidence": line.get("text_confidence"),
                    "is_handwritten": line.get("is_handwritten"),
                    "is_printed": line.get("is_printed"),
                    "cell_row": line.get("cell_row"),
                    "cell_column": line.get("cell_column"),
                    "parent_id": line.get("parent_id"),
                    "children_ids": list(line.get("children_ids") or []),
                    "image_names": [im.canonical_name for im in imgs],
                    "conversion_output": line.get("conversion_output"),
                }
                self.lines.append(entry)
                for name in entry["image_names"]:
                    self.by_image_name.setdefault(name, []).append(entry)

    def match_lines(
        self,
        text: str,
        image_names: list[str],
        *,
        prefer_leaf: bool = True,
    ) -> tuple[list[str], int | None, BoundingBox | None, float | None, bool | None, bool | None]:
        """Find matching lines.json entries for a reconstructed block."""
        matched: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Direct image-reference match (highest precision)
        for name in image_names:
            for entry in self.by_image_name.get(name, []):
                if entry["type"] == "table":
                    continue
                if entry["id"] not in seen_ids:
                    seen_ids.add(entry["id"])
                    matched.append(entry)

        # 2. Text fingerprint match across non-container lines (skip giant outer table nodes).
        #    Prefer lines at or after self.cursor to preserve monotonic page/reading order and
        #    avoid spurious cross-page substring matches on common words like "direction".
        fp = _norm_match_key(text)
        if fp:
            candidates = [
                (idx, entry)
                for idx, entry in enumerate(self.lines)
                if entry["fp"]
                and (not prefer_leaf or entry["type"] not in {"table"})
            ]
            # Try forward window from cursor first (with slight lookback for multi-segment lines)
            lookback = max(0, self.cursor - 6)
            forward_hits: list[tuple[int, dict[str, Any]]] = []
            fallback_hits: list[tuple[int, dict[str, Any]]] = []
            for idx, entry in candidates:
                efp = entry["fp"]
                if len(efp) < 2:
                    hit = efp == fp
                elif len(efp) < 10:
                    hit = efp == fp or (len(fp) <= 24 and efp in fp)
                else:
                    hit = efp == fp or (efp in fp) or (len(fp) >= 10 and fp in efp)
                if not hit:
                    continue
                if idx >= lookback:
                    forward_hits.append((idx, entry))
                else:
                    fallback_hits.append((idx, entry))

            chosen = forward_hits if forward_hits else fallback_hits
            # Restrict to the primary (first/dominant) page among chosen hits so a single stray
            # match on another page never contaminates provenance.
            if chosen:
                page_counts: dict[int, int] = {}
                for _, entry in chosen:
                    p = entry["page"]
                    page_counts[p] = page_counts.get(p, 0) + 1
                # If we already have direct image matches, prefer their page.
                if matched:
                    target_page = matched[0]["page"]
                else:
                    target_page = max(
                        page_counts.items(),
                        key=lambda kv: (kv[1], -kv[0]),
                    )[0]
                max_idx = self.cursor
                for idx, entry in chosen:
                    if entry["page"] != target_page:
                        continue
                    if entry["id"] not in seen_ids:
                        seen_ids.add(entry["id"])
                        matched.append(entry)
                        if idx > max_idx:
                            max_idx = idx
                self.cursor = max_idx

        if not matched:
            return [], None, None, None, None, None

        # Prefer leaf text/diagram lines over complex_cell if both matched on the same page
        leaf = [m for m in matched if m["type"] not in {"table", "complex_cell", "list_item"}]
        use = leaf if leaf else matched
        pages = sorted({m["page"] for m in use if m.get("page") is not None})
        page_num = pages[0] if pages else None

        # Merge bounding boxes on the primary page
        bboxes = [m["bbox"] for m in use if m.get("bbox") is not None and m["page"] == page_num]
        merged_bbox: BoundingBox | None = None
        if bboxes:
            x0 = min(b.top_left_x for b in bboxes)
            y0 = min(b.top_left_y for b in bboxes)
            x1 = max(b.top_left_x + b.width for b in bboxes)
            y1 = max(b.top_left_y + b.height for b in bboxes)
            merged_bbox = BoundingBox(
                top_left_x=x0,
                top_left_y=y0,
                width=max(0.0, x1 - x0),
                height=max(0.0, y1 - y0),
            )

        confs = [
            float(m["confidence"])
            for m in use
            if isinstance(m.get("confidence"), (int, float))
        ]
        min_conf = min(confs) if confs else None
        hw_flags = [m["is_handwritten"] for m in use if m.get("is_handwritten") is not None]
        pr_flags = [m["is_printed"] for m in use if m.get("is_printed") is not None]
        is_hw = any(hw_flags) if hw_flags else None
        is_pr = all(pr_flags) if pr_flags else None
        line_ids = [m["id"] for m in use]
        return line_ids, page_num, merged_bbox, min_conf, is_hw, is_pr


def _is_header_table_row(cells_text: list[str]) -> bool:
    joined = " ".join(cells_text).lower()
    header_tokens = ("class", "subject", "f. m.", "f.m.", "full marks", "max marks", "time", "date", "roll")
    hits = sum(1 for tok in header_tokens if tok in joined)
    return hits >= 2


def _classify_question_image_role(
    ref: ParsedImageRef,
    *,
    col_index: int | None,
    cell_text_without_images: str,
    preceding_text: str,
) -> AssetRole:
    if col_index == 0 and not cell_text_without_images.strip():
        return "question_identifier"
    # Graphical MCQ option: preceded immediately by (a)/(b)/(c)/(d) or a)/b)/c)/d)
    if re.search(r"(?:\([a-d]\)|[a-d]\))\s*$", preceding_text.strip(), re.IGNORECASE):
        return "mcq_graphical_option"
    return "question_diagram"


def _classify_answer_image_role(
    ref: ParsedImageRef,
    *,
    in_header: bool,
    preceding_text: str,
    line_type: str | None,
) -> AssetRole:
    if in_header:
        return "teacher_annotation"
    if line_type == "text":
        return "handwritten_text_region"
    # Very wide & tall crop inside a prose paragraph is often handwritten lines Mathpix turned into a crop
    if ref.bounding_box and ref.bounding_box.width > 1200 and ref.bounding_box.height > 400:
        return "handwritten_text_region"
    # Small/medium crop right after an MCQ option or inside an answer -> student diagram
    return "student_answer_diagram"


def reconstruct_document(
    *,
    document_id: str,
    document_type: DocumentType,
    mmd_text: str,
    lines_data: dict | list | None = None,
    images_dir: Path | None = None,
    page_renders: dict[int, Path] | None = None,
    source_pack_dir: str = "",
) -> NormalizedDocument:
    """Stage A0: Reconstruct normalized blocks & typed visual assets from Mathpix OCR."""
    ast_root, parse_warnings = parse_mmd_ast(mmd_text)
    pages = _extract_pages_from_lines(lines_data)
    line_index = _LineIndex(pages)
    page_renders = page_renders or {}

    # Build disk image inventory (safe local lookup only; never fetches external URLs)
    disk_images: dict[str, Path] = {}
    if images_dir is not None and images_dir.is_dir():
        for p in sorted(images_dir.iterdir()):
            if p.is_file():
                disk_images[p.name] = p

    page_dims: list[PageDimension] = []
    for idx, page in enumerate(pages, start=1):
        pnum = int(page.get("page") or idx)
        pconf = page.get("page_confidence")
        if isinstance(pconf, dict):
            pconf = pconf.get("confidence")
        render = page_renders.get(pnum)
        page_dims.append(
            PageDimension(
                page_number=pnum,
                width=page.get("page_width") or page.get("width"),
                height=page.get("page_height") or page.get("height"),
                page_confidence=float(pconf) if isinstance(pconf, (int, float)) else None,
                image_id=page.get("image_id"),
                render_path=str(render) if render else None,
            )
        )

    blocks: list[DocumentBlock] = []
    assets_by_name: dict[str, TypedImageAsset] = {}
    warnings: list[str] = list(parse_warnings)
    reading_order = 0
    seen_first_question_or_answer = False

    def _register_asset(
        ref: ParsedImageRef,
        role: AssetRole,
        *,
        page_hint: int | None = None,
        note: str = "",
    ) -> TypedImageAsset:
        existing = assets_by_name.get(ref.canonical_name)
        if existing is not None:
            if existing.asset_role == "unknown" and role != "unknown":
                existing.asset_role = role
            if existing.page_number is None and (ref.page_number or page_hint):
                existing.page_number = ref.page_number or page_hint
            return existing
        local_path = disk_images.get(ref.canonical_name)
        status = "resolved_crop" if local_path is not None else "missing"
        # Look up bbox from lines.json if ref didn't encode it
        bbox = ref.bounding_box
        page_num = ref.page_number or page_hint
        if (bbox is None or page_num is None) and ref.canonical_name in line_index.by_image_name:
            linfo = line_index.by_image_name[ref.canonical_name][0]
            bbox = bbox or linfo.get("bbox")
            page_num = page_num or linfo.get("page")
        asset = TypedImageAsset(
            asset_id=f"{document_type[:1]}_img_{len(assets_by_name) + 1:03d}",
            document_type=document_type,
            document_id=document_id,
            page_number=page_num,
            asset_role=role,
            source_reference=ref.raw_ref,
            storage_reference=str(local_path) if local_path else ref.canonical_name,
            bounding_box=bbox,
            resolution_status=status,
            notes=[note] if note else [],
        )
        assets_by_name[ref.canonical_name] = asset
        return asset

    def _add_block(
        *,
        block_type: str,
        raw_text: str,
        image_refs: list[ParsedImageRef],
        structural_context: dict[str, Any] | None = None,
        extra_warnings: list[str] | None = None,
    ) -> DocumentBlock:
        nonlocal reading_order
        reading_order += 1
        tagged_text, _ = _replace_images_with_tags(raw_text)
        norm_text = normalize_unicode_preserving_math(tagged_text)
        img_names = [r.canonical_name for r in image_refs]
        line_ids, page_num, bbox, conf, is_hw, is_pr = line_index.match_lines(
            tagged_text, img_names
        )
        if page_num is None:
            for r in image_refs:
                if r.page_number is not None:
                    page_num = r.page_number
                    break
        blk_warnings = list(extra_warnings or [])
        if re.search(r"<\s*smiles\s*>", raw_text, re.IGNORECASE):
            blk_warnings.append("unexpected_smiles_markup")
        blk = DocumentBlock(
            block_id=f"{document_type[:1]}_blk_{reading_order:04d}",
            document_id=document_id,
            document_type=document_type,
            page_number=page_num,
            reading_order=reading_order,
            block_type=block_type,  # type: ignore[arg-type]
            raw_text=raw_text,
            normalized_text=norm_text,
            source_line_ids=line_ids,
            bounding_box=bbox,
            image_refs=img_names,
            math_expressions=extract_math_expressions(raw_text),
            confidence=conf,
            is_handwritten=is_hw,
            is_printed=is_pr,
            structural_context=structural_context or {},
            normalization_warnings=blk_warnings,
        )
        blocks.append(blk)
        return blk

    # Walk top-level AST nodes and produce clean blocks
    for node_idx, node in enumerate(ast_root.children):
        if node.kind == "heading":
            norm_h = normalize_unicode_preserving_math(node.text)
            pid = parse_identifier(norm_h)
            if pid.kind == "section":
                btype = "section_heading"
                seen_first_question_or_answer = True
                extra_ctx = {
                    "ast_kind": "heading",
                    "top_index": node_idx,
                    "section_meta": parse_section_header_metadata(norm_h),
                }
            elif not seen_first_question_or_answer:
                btype = "document_header"
                extra_ctx = {"ast_kind": "heading", "top_index": node_idx}
            elif document_type == "answer_script" and is_continuation_cover_sheet_line(norm_h):
                btype = "continuation_header"
                extra_ctx = {"ast_kind": "heading", "top_index": node_idx, "is_continuation_header": True}
            else:
                btype = "question_heading" if document_type == "question_paper" else "answer_heading"
                extra_ctx = {"ast_kind": "heading", "top_index": node_idx}
            _add_block(
                block_type=btype,
                raw_text=node.text,
                image_refs=[],
                structural_context=extra_ctx,
            )
            continue

        if node.kind == "table":
            table_id = f"tbl_{node_idx}"
            for row_idx, row in enumerate(node.children):
                cell_texts = [flatten_ast_text(cell) for cell in row.children]
                row_imgs = collect_ast_images(row)

                # Metadata header table (e.g. Class - X | Subject-Physics | F. M.- 20)
                if not seen_first_question_or_answer and _is_header_table_row(cell_texts):
                    _add_block(
                        block_type="document_header",
                        raw_text=" | ".join(cell_texts),
                        image_refs=row_imgs,
                        structural_context={
                            "ast_kind": "table_row",
                            "table_id": table_id,
                            "row_index": row_idx,
                            "cells": cell_texts,
                            "is_metadata_row": True,
                        },
                    )
                    continue

                seen_first_question_or_answer = True
                # Classify images per cell in the row
                cell_image_map: dict[int, list[str]] = {}
                for col_idx, cell in enumerate(row.children):
                    cell_raw = flatten_ast_text(cell)
                    cell_text_no_imgs = re.sub(r"\[\[IMAGE:[^\]]+\]\]", "", cell_raw).strip()
                    cell_imgs = collect_ast_images(cell)
                    cell_image_map[col_idx] = [im.canonical_name for im in cell_imgs]
                    for im in cell_imgs:
                        tag = f"[[IMAGE:{im.canonical_name}]]"
                        pos_tag = cell_raw.find(tag)
                        prec = cell_raw[:pos_tag] if pos_tag >= 0 else ""
                        role = (
                            _classify_question_image_role(
                                im,
                                col_index=col_idx,
                                cell_text_without_images=cell_text_no_imgs,
                                preceding_text=prec,
                            )
                            if document_type == "question_paper"
                            else _classify_answer_image_role(
                                im,
                                in_header=False,
                                preceding_text=prec,
                                line_type=(
                                    line_index.by_image_name[im.canonical_name][0].get("type")
                                    if im.canonical_name in line_index.by_image_name
                                    else None
                                ),
                            )
                        )
                        _register_asset(im, role)

                _add_block(
                    block_type="table_row",
                    raw_text=" | ".join(cell_texts),
                    image_refs=row_imgs,
                    structural_context={
                        "ast_kind": "table_row",
                        "table_id": table_id,
                        "row_index": row_idx,
                        "col_count": len(row.children),
                        "cells": cell_texts,
                        "cells_normalized": [
                            normalize_unicode_preserving_math(c) for c in cell_texts
                        ],
                        "cell_images": cell_image_map,
                        "cell_lists": [
                            [
                                {
                                    "label": item.label,
                                    "text": normalize_unicode_preserving_math(
                                        flatten_ast_text(item)
                                    ),
                                    "raw_text": flatten_ast_text(item),
                                }
                                for sub in cell.children
                                if sub.kind == "list"
                                for item in sub.children
                            ]
                            for cell in row.children
                        ],
                    },
                )
            continue

        if node.kind == "list":
            seen_first_question_or_answer = True
            for item_idx, item in enumerate(node.children):
                item_raw = flatten_ast_text(item)
                item_imgs = collect_ast_images(item)
                for im in item_imgs:
                    ltype = (
                        line_index.by_image_name[im.canonical_name][0].get("type")
                        if im.canonical_name in line_index.by_image_name
                        else None
                    )
                    role: AssetRole = (
                        "question_diagram"
                        if document_type == "question_paper"
                        else _classify_answer_image_role(
                            im,
                            in_header=False,
                            preceding_text=item_raw,
                            line_type=ltype,
                        )
                    )
                    _register_asset(im, role)
                btype = (
                    "subquestion"
                    if document_type == "question_paper"
                    else "answer_paragraph"
                )
                _add_block(
                    block_type=btype,
                    raw_text=item_raw,
                    image_refs=item_imgs,
                    structural_context={
                        "ast_kind": "list_item",
                        "list_env": node.env,
                        "item_index": item_idx,
                        "item_label": item.label,
                        "item_label_normalized": clean_multiline_identifier(item.label),
                    },
                )
            continue

        if node.kind == "paragraph":
            # Split multi-line paragraphs into individual logical lines while keeping context
            lines_in_para = [ln for ln in node.text.split("\n") if ln.strip()]
            for line_raw in lines_in_para:
                line_tagged, line_imgs = _replace_images_with_tags(line_raw)
                line_norm = normalize_unicode_preserving_math(line_tagged)
                line_no_imgs = re.sub(r"\[\[IMAGE:[^\]]+\]\]", "", line_norm).strip()

                # Determine whether we've entered the actual Q/A body
                pid = parse_identifier(line_no_imgs)
                starts_q_or_a = (
                    pid.kind in {"parent", "compound", "section"}
                    or bool(_PARENT_Q_RE.match(line_no_imgs))
                    or bool(_COMPOUND_Q_RE.match(line_no_imgs))
                )
                if starts_q_or_a:
                    seen_first_question_or_answer = True

                in_header = not seen_first_question_or_answer
                for im in line_imgs:
                    ltype = (
                        line_index.by_image_name[im.canonical_name][0].get("type")
                        if im.canonical_name in line_index.by_image_name
                        else None
                    )
                    role = (
                        "question_diagram"
                        if document_type == "question_paper"
                        else _classify_answer_image_role(
                            im,
                            in_header=in_header,
                            preceding_text=line_norm,
                            line_type=ltype,
                        )
                    )
                    _register_asset(im, role)

                if in_header:
                    btype = "document_header"
                elif document_type == "answer_script" and is_continuation_cover_sheet_line(line_no_imgs):
                    btype = "continuation_header"
                elif pid.kind == "section":
                    btype = "section_heading"
                elif pid.kind == "parent" and len(line_no_imgs) <= 20:
                    btype = (
                        "question_heading"
                        if document_type == "question_paper"
                        else "answer_heading"
                    )
                elif not line_no_imgs and line_imgs:
                    btype = (
                        "diagram"
                        if document_type == "question_paper"
                        else "student_drawing"
                    )
                else:
                    btype = (
                        "question_stem"
                        if document_type == "question_paper"
                        else "answer_paragraph"
                    )

                _add_block(
                    block_type=btype,
                    raw_text=line_raw,
                    image_refs=line_imgs,
                    structural_context={
                        "ast_kind": "paragraph_line",
                        "top_index": node_idx,
                    },
                )

    # Register any disk images not referenced in MMD so nothing is silently dropped
    for fname, _fpath in disk_images.items():
        if fname not in assets_by_name:
            ref = parse_image_reference(fname)
            _register_asset(
                ref,
                "unknown",
                note="Image file present on disk but not referenced in MMD.",
            )

    # Extract document-level metadata (exam title, subject, class, declared full marks)
    metadata = _extract_document_metadata(blocks)

    return NormalizedDocument(
        document_id=document_id,
        document_type=document_type,
        source_pack_dir=source_pack_dir,
        raw_mmd=mmd_text,
        page_count=len(page_dims) or max((b.page_number or 0 for b in blocks), default=0),
        page_dimensions=page_dims,
        blocks=blocks,
        image_assets=list(assets_by_name.values()),
        metadata=metadata,
        normalization_warnings=warnings,
    )


def _extract_document_metadata(blocks: list[DocumentBlock]) -> dict[str, Any]:
    """Extract non-PII exam metadata (class, subject, full marks, exam title) from header blocks."""
    meta: dict[str, Any] = {}
    header_texts = [
        b.normalized_text for b in blocks if b.block_type == "document_header"
    ]
    joined = "\n".join(header_texts)
    if not joined:
        return meta

    # Exam title
    for line in header_texts:
        if any(tok in line.lower() for tok in ("examination", "exam", "test", "assessment")):
            meta["exam_title"] = line.strip()
            break

    # Subject
    sub_m = re.search(
        r"\bSubject\s*[-:]?\s*([A-Za-z][A-Za-z &/]{1,40}?)(?:\s*\||\s*$|_)",
        joined,
        re.IGNORECASE,
    )
    if sub_m:
        meta["subject_guess"] = sub_m.group(1).strip(" .-_")

    # Class level (Roman or Arabic)
    cls_m = re.search(
        r"\bClass\s*[-:]?\s*(XII|XI|IX|X|VIII|VII|VI|IV|V|III|II|I|\d{1,2})\b",
        joined,
        re.IGNORECASE,
    )
    if cls_m:
        raw_cls = cls_m.group(1).upper()
        roman_map = {
            "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
            "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12,
        }
        meta["class_level"] = roman_map.get(raw_cls) or (int(raw_cls) if raw_cls.isdigit() else raw_cls)

    # Full marks / Max marks (F. M.- 20, Full Marks: 80, Maximum Marks - 50)
    fm_m = re.search(
        r"\b(?:F\.?\s*M\.?|Full\s+Marks?|Max(?:imum)?\s+Marks?)\s*[-:.]?\s*(\d+(?:\.\d+)?)\b",
        joined,
        re.IGNORECASE,
    )
    if fm_m:
        try:
            meta["declared_max_marks"] = float(fm_m.group(1))
        except ValueError:
            pass

    return meta
