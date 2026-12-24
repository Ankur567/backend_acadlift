"""Extract clean, section-indexed text chunks from the AcadLift frontend website source.

Reads the Next.js website source files under ``frontend/src/`` and builds a structured
chunk corpus suitable for BM25 + optional dense vector RAG retrieval.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from app.core.config import BACKEND_ROOT, WEBSITE_RAG_INDEX_PATH

DEFAULT_FRONTEND_SRC = BACKEND_ROOT.parent / "frontend" / "src"

# Keys in TS/TSX data objects whose string values represent real user-visible copy.
_COPY_PROP_KEYS = {
    "title",
    "default",
    "description",
    "label",
    "detail",
    "summary",
    "body",
    "answer",
    "question",
    "headline",
    "eyebrow",
    "phase",
    "status",
    "tag",
    "metric",
    "previewMetric",
    "badge",
    "layer",
    "tech",
    "sublabel",
    "kpi",
    "name",
    "focus",
    "wedgeNote",
    "role",
    "AlmaOrOrg",
    "bio",
    "strengthTag",
    "tabLabel",
    "boardTag",
    "subjectMeta",
    "questionNo",
    "questionPrompt",
    "misconceptionTitle",
    "evidenceSummary",
    "teacherAction",
    "affectedCount",
    "ocrEngineTag",
    "confidenceLabel",
    "annotation",
    "text",
    "topic",
    "students",
    "sub",
    "primaryLabel",
    "secondaryLabel",
    "suffix",
}

_TAILWIND_OR_CODE_RE = re.compile(
    r"^(?:[a-z0-9:/_.\[\]#%-]+\s+){1,}[a-z0-9:/_.\[\]#%-]+$"
)
_CSS_UTILITY_HINT_RE = re.compile(
    r"(?:^|\s)(?:flex|grid|rounded-|px-|py-|mt-|mb-|mx-|my-|text-\[|bg-|border-|sm:|md:|lg:|hover:|focus-|inline-flex|items-|justify-|gap-|space-y-|size-|w-|h-|min-h-|max-w-|col-span-|z-\d|inset-|absolute|relative|sticky|overflow-|transition|duration-|shadow-)"
)
_JSX_ATTR_RE = re.compile(
    r"""\b(?:className|d|viewBox|stroke|strokeWidth|strokeLinecap|strokeDasharray|fill|style|layoutId|key|role|id|href|type|accept|aria-hidden|aria-selected|aria-expanded|aria-controls|target|rel|width|height|size|stroke-width|cx|cy|r|x1|y1|x2|y2)\s*=\s*(?:"[^"]*"|'[^']*'|\{\{[\s\S]*?\}\}|\{[^}]*\})"""
)
_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9._-]*[^>]*?>")


@dataclass(frozen=True)
class WebsiteChunk:
    id: str
    section: str
    title: str
    anchor: str
    source_file: str
    keywords: list[str]
    content: str
    embedding: list[float] | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if data["embedding"] is None:
            data.pop("embedding", None)
        return data


@dataclass(frozen=True)
class _SourceSpec:
    rel_path: str
    section: str
    title: str
    anchor: str
    keywords: tuple[str, ...]
    mode: str  # "ts_data" | "jsx_sections" | "jsx_full"
    section_markers: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = ()


# Complete manifest of website files covering all public product copy, workspaces,
# live pipeline specifications, and onboarding/auth flows.
WEBSITE_SOURCE_SPECS: tuple[_SourceSpec, ...] = (
    _SourceSpec(
        rel_path="app/layout.tsx",
        section="Product Overview",
        title="AcadLift Site Title & Core Positioning",
        anchor="/#top",
        keywords=("acadlift", "marks to mastery", "handwritten exams", "learning intelligence", "ocr"),
        mode="ts_data",
    ),
    _SourceSpec(
        rel_path="components/marketing/marketing-data.ts",
        section="Marketing Data",
        title="Platform Data",
        anchor="/#top",
        keywords=("acadlift", "features", "loop", "trust", "architecture", "market", "founders"),
        mode="jsx_sections",
        section_markers=(
            (
                "export const marqueeCapabilities",
                "Capabilities & School Context",
                "Platform Capabilities & Indian School Context",
                "/#features",
                ("capabilities", "ocr", "mathpix", "latex", "cbse", "icse", "classes 5-10", "science", "math", "rbac"),
            ),
            (
                "export const heroScripts",
                "Live Script Diagnosis Examples",
                "Sample Handwritten Script Diagnoses (Science, Physics, Maths)",
                "/#top",
                ("examples", "handwriting", "refraction", "moment", "quadratic", "misconception", "monday move", "latex"),
            ),
            (
                "export const reportCardSignals",
                "The Assessment Gap",
                "Four Diagnostic Signals Beyond a Report Card Score",
                "/#problem",
                ("assessment gap", "report card", "68/100", "misconception", "early signal", "intervention", "progress loop"),
            ),
            (
                "export const closedLoopSteps",
                "How It Works (5-Stage Loop)",
                "The 5-Stage Closed Learning Intelligence Loop",
                "/#loop",
                ("how it works", "capture", "understand", "diagnose", "intervene", "measure", "workflow", "upload", "ocr"),
            ),
            (
                "export const trustPillars",
                "AI Safety & Trust",
                "Pedagogical Guardrails & School Data Isolation",
                "/#architecture",
                ("trust", "safety", "explainable", "curriculum", "evidence", "uncertain", "human in the loop", "privacy", "security", "rbac", "tenant isolation"),
            ),
            (
                "export const architectureNodes",
                "Technical Architecture",
                "Cloud & AI Architecture Stack (Next.js, FastAPI, Textract, Mathpix, Bedrock, S3)",
                "/#architecture",
                ("architecture", "tech stack", "aws", "nextjs", "fastapi", "s3", "textract", "mathpix", "bedrock", "cognito", "llm"),
            ),
            (
                "export const marketMetrics",
                "Market & Go-To-Market",
                "India School Market (UDISE+ 2024–25) & B2B SaaS Rollout",
                "/#investors",
                ("market", "india", "udise", "schools", "students", "b2b", "saas", "pricing", "pilot", "gtm", "subscription"),
            ),
            (
                "export const competitiveLandscape",
                "Competitive Positioning & Roadmap",
                "Competitors (Smartail DeepGrade, AssessPrep, Ei ASSET) & Product Roadmap",
                "/#investors",
                ("competitors", "comparison", "smartail", "deepgrade", "assessprep", "ei asset", "roadmap", "live today", "next 90 days"),
            ),
            (
                "export const founders",
                "Founding Team",
                "AcadLift Founders (Ankur Manna & Alok Guha)",
                "/#investors",
                ("founders", "team", "ankur manna", "alok guha", "jadavpur university", "omnirises", "who built"),
            ),
        ),
    ),
    _SourceSpec(
        rel_path="components/marketing/marketing-page.tsx",
        section="Landing Page",
        title="Landing Page Narrative",
        anchor="/#top",
        keywords=("acadlift", "hero", "features", "workspaces", "north star"),
        mode="jsx_sections",
        section_markers=(
            (
                "function FeatureBentoSection()",
                "Product Features",
                "Complete Product Suite: OCR, Evidence, LaTeX, Heatmaps, Reports & Longitudinal Tracking",
                "/#features",
                ("features", "handwritten", "side by side", "line level", "rubric", "latex", "diagram", "heatmap", "misconception", "parent report", "timeline", "principal"),
            ),
            (
                "{/* 1. Kinetic Flagship Hero */}",
                "Product Overview",
                "AcadLift Hero Overview & Core Value Proposition",
                "/#top",
                ("what is acadlift", "overview", "marks to mastery", "handwritten exams", "aws", "cbse", "icse", "monday teaching plan"),
            ),
            (
                "{/* 9. North Star Cinema Finale */}",
                "Vision & Transparency",
                "Our North Star, Workspace Launchpad & Live vs Demo Transparency Note",
                "/#top",
                ("north star", "vision", "demo", "live", "transparency", "scope", "mock data", "student workspace", "teacher workspace", "principal"),
            ),
        ),
    ),
    _SourceSpec(
        rel_path="components/marketing/investor-sections.tsx",
        section="Product & Strategy",
        title="Assessment Gap, Safety, Architecture & Institutional Wedge",
        anchor="/#problem",
        keywords=("problem", "loop", "trust", "architecture", "market", "saas"),
        mode="jsx_sections",
        section_markers=(
            (
                "export function ProblemContrastSection()",
                "The Assessment Gap",
                "Why Report Card Marks (68/100) Miss Student Understanding",
                "/#problem",
                ("problem", "marks", "understanding", "68/100", "report card", "diagnostic"),
            ),
            (
                "export function ClosedLoopSection()",
                "How It Works (5-Stage Loop)",
                "Paper In, Monday Teaching Clarity Out",
                "/#loop",
                ("closed loop", "zero new hardware", "no student app", "paper exams"),
            ),
            (
                "export function TrustAndArchitectureSection()",
                "AI Safety & Trust",
                "Explainable Assessment AI & Working FastAPI Pipeline on AWS",
                "/#architecture",
                ("explainable", "overconfident", "strong", "partial", "weak", "uncertain", "aws", "fastapi", "s3", "rbac"),
            ),
            (
                "export function InvestorThesisSection()",
                "Market & Go-To-Market",
                "India Beachhead Wedge, Why AcadLift Wins, B2B School SaaS & Team",
                "/#investors",
                ("beachhead", "private cbse icse", "b2b saas", "annual institutional contract", "per-student", "pricing", "founders", "competitive"),
            ),
        ),
    ),
    _SourceSpec(
        rel_path="components/marketing/workspace-showcase.tsx",
        section="Workspaces",
        title="Workspaces Overview",
        anchor="/#workspaces",
        keywords=("workspaces", "teacher", "principal", "student", "upload"),
        mode="jsx_sections",
        section_markers=(
            (
                "function TeacherPreviewPane()",
                "Workspaces",
                "Teacher Workspace: Class Overview, Misconception Clustering & Parent Reports",
                "/#workspaces",
                ("teacher workspace", "reteach", "misconceptions", "parent brief", "answer review", "class 10a"),
            ),
            (
                "function PrincipalPreviewPane()",
                "Workspaces",
                "Principal Command: 3-Year School Learning Health & Cohort Lift",
                "/#workspaces",
                ("principal workspace", "principal command", "3-year", "cohort lift", "support cohort", "school leaders", "workload"),
            ),
            (
                "function StudentLivePreviewPane()",
                "Workspaces",
                "Student & Live Paper Pipeline: File Formats, Stages & Live OCR Execution",
                "/#workspaces",
                ("student workspace", "live pipeline", "upload", "pdf", "png", "jpeg", "webp", "25 mb", "40 photos", "separate", "combined"),
            ),
            (
                "export function WorkspaceShowcase()",
                "Workspaces",
                "Three School Decisions: Teacher, Principal & Student Workspaces",
                "/#workspaces",
                ("teacher", "principal", "student", "decisions", "demo", "live backend"),
            ),
        ),
    ),
    _SourceSpec(
        rel_path="components/landing.tsx",
        section="Workspace Hub",
        title="App Home (/app) — Choosing Teacher, Principal, or Live Student Workspace",
        anchor="/app",
        keywords=("app home", "workspace chooser", "teacher view", "principal view", "student view", "school telescope"),
        mode="jsx_full",
    ),
    _SourceSpec(
        rel_path="components/student-live.tsx",
        section="Live Student Pipeline",
        title="Live Paper Upload Rules, Accepted Formats & Pipeline Stages",
        anchor="/student",
        keywords=("upload", "formats", "pdf", "images", "40 images", "25 mb", "txt", "md", "ocr", "manual review", "pipeline stages"),
        mode="ts_data",
    ),
    _SourceSpec(
        rel_path="components/auth/signup-view.tsx",
        section="Accounts & Onboarding",
        title="Signing Up, Roles & Verification (Email or Mobile via AWS Cognito)",
        anchor="/signup",
        keywords=("sign up", "login", "account", "email", "mobile", "phone", "teacher", "principal", "student", "onboarding", "cognito"),
        mode="jsx_full",
    ),
)


def _clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"\\n(?![A-Za-z])", " ", text)
    text = re.sub(r"\\t(?![A-Za-z])", " ", text)
    text = text.replace("\\'", "'").replace('\\"', '"')
    # Collapse double backslashes from JS string literals cleanly
    text = text.replace("\\\\", "\\")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_meaningful_copy(text: str) -> bool:
    if not text or len(text) < 3:
        return False
    # Ignore URLs/paths/identifiers/code expressions/media queries
    if text.startswith(("http://", "https://", "/", "#", "./", "../", "@", "bg-", "text-", "border-", "(prefers-color-scheme")):
        return False
    if "%s" in text or "))}" in text or "});" in text or "=>" in text:
        return False
    if text in {
        "use client", "GET", "POST", "PUT", "DELETE", "PATCH", "true", "false", "null", "undefined",
        "Primary sections", "Mobile sections", "Close navigation menu", "Open navigation menu",
        "Toggle light and dark mode", "Open navigation", "Close navigation",
    }:
        return False
    if re.fullmatch(r"[A-Za-z0-9_./:-]+", text) and not re.search(r"[A-Z][a-z]{2,}", text):
        # Single code token / identifier unless it's an uppercase acronym or title word
        if not re.fullmatch(r"(?:CBSE|ICSE|NCERT|OCR|AWS|S3|RBAC|PDF|PNG|JPEG|WEBP|LaTeX|Mathpix|Bedrock|FastAPI|STRONG|PARTIAL|WEAK|REVIEW|CAPTURE|UNDERSTAND|DIAGNOSE|INTERVENE|MEASURE)", text):
            return False
    if _CSS_UTILITY_HINT_RE.search(text):
        return False
    if _TAILWIND_OR_CODE_RE.match(text) and not re.search(r"[A-Z]", text) and len(text.split()) >= 2:
        # Looks like lowercase utility classes
        if any("-" in tok or ":" in tok or "/" in tok for tok in text.split()):
            return False
    if any(sym in text for sym in ("===", "!==", "className=", "setState", "useEffect", "useState", "tailwind")):
        return False
    # Require at least one letter
    return bool(re.search(r"[A-Za-z]", text))


def _extract_ts_strings(source: str) -> list[str]:
    """Extract human-readable copy strings from TS data declarations and copy properties."""
    pieces: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = _clean_text(raw)
        if _is_meaningful_copy(cleaned) and cleaned not in seen:
            seen.add(cleaned)
            pieces.append(cleaned)

    # 0. Extract numeric metric objects: value: 14.71, ..., suffix: " Lakh", label: "Schools across India"
    metric_pattern = re.compile(
        r"""value:\s*([0-9.]+)\s*,[\s\S]{0,120}?suffix:\s*"([^"]+)"\s*,\s*label:\s*"([^"]+)"(?:\s*,\s*sublabel:\s*"([^"]+)")?"""
    )
    for match in metric_pattern.finditer(source):
        val, suffix, label, sublabel = match.groups()
        combined = f"{val}{suffix} {label}" + (f" — {sublabel}" if sublabel else "")
        _add(combined)

    # 1. Extract explicit copy property assignments: key: "value" or key: 'value'
    prop_pattern = re.compile(
        r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')"""
    )
    for match in prop_pattern.finditer(source):
        key = match.group(1)
        val = match.group(2) if match.group(2) is not None else match.group(3)
        if key in _COPY_PROP_KEYS and key != "suffix" and val:
            _add(val)

    # 2. Extract standalone quoted strings inside string arrays (e.g., deliverables, items, chips)
    # Find array blocks `[ ... ]` containing mostly quoted strings
    str_lit_pattern = re.compile(r'"((?:[^"\\]|\\.){8,})"|\'((?:[^\'\\]|\\.){8,})\'')
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "export type ", "type ", "//", "/*", "*")):
            continue
        if "className" in stripped or "href:" in stripped or "color:" in stripped or "tone:" in stripped:
            continue
        for match in str_lit_pattern.finditer(stripped):
            val = match.group(1) if match.group(1) is not None else match.group(2)
            if val and (" " in val or val.startswith("Class ")):
                _add(val)

    return pieces


def _extract_jsx_text(source: str) -> list[str]:
    """Extract user-visible text from JSX markup and embedded string literals."""
    pieces: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = _clean_text(raw)
        if _is_meaningful_copy(cleaned) and cleaned not in seen:
            seen.add(cleaned)
            pieces.append(cleaned)

    # Remove import statements & comments
    cleaned_src = re.sub(r"^import\s+[\s\S]*?;\s*$", "", source, flags=re.MULTILINE)
    cleaned_src = re.sub(r"/\*[\s\S]*?\*/", " ", cleaned_src)
    cleaned_src = re.sub(r"^\s*//.*$", "", cleaned_src, flags=re.MULTILINE)

    # Extract explicit JSX copy props like text="...", title="...", subtitle="...", hint="...", label="..."
    jsx_prop_re = re.compile(
        r"""\b(?:text|title|subtitle|hint|label|placeholder|aria-label)\s*=\s*(?:"([^"]+)"|\{"([^"]+)"\})"""
    )
    for match in jsx_prop_re.finditer(cleaned_src):
        val = match.group(1) or match.group(2)
        if val:
            _add(val)

    # Also capture copy inside TS data structures within the JSX file
    for item in _extract_ts_strings(cleaned_src):
        _add(item)

    # Strip JSX attributes & extract text between > and <
    no_attrs = _JSX_ATTR_RE.sub("", cleaned_src)
    for match in re.finditer(r">([^<>{}]+)<", no_attrs):
        raw = match.group(1)
        if raw:
            _add(raw)

    # Also catch JSX blocks with inline tags like `<strong>text</strong>`
    # by collapsing simple inline tags inside paragraph/heading blocks
    block_re = re.compile(r"<(?:p|h1|h2|h3|h4|li|span|div)[^>]*>([\s\S]{15,700}?)</(?:p|h1|h2|h3|h4|li)>")
    for match in block_re.finditer(no_attrs):
        inner = match.group(1)
        # Skip blocks that contain JS logic/map loops
        if ".map(" in inner or "&&" in inner or "?" in inner and ":" in inner:
            continue
        inner = re.sub(r"\{\" \"\}|\{' '\}", " ", inner)
        inner = re.sub(r"\{[^}]+\}", " ", inner)
        inner = _TAG_RE.sub(" ", inner)
        _add(inner)

    # Deduplicate substrings where a short fragment is already contained in a longer extracted sentence
    filtered: list[str] = []
    for item in pieces:
        if any(item != other and item in other and len(other) > len(item) + 4 for other in pieces):
            continue
        filtered.append(item)

    return filtered


def _split_into_chunks(
    text_items: Iterable[str],
    *,
    base_id: str,
    section: str,
    title: str,
    anchor: str,
    source_file: str,
    keywords: tuple[str, ...],
    max_chars: int = 1100,
) -> list[WebsiteChunk]:
    items = [item.strip() for item in text_items if item.strip()]
    if not items:
        return []

    chunks: list[WebsiteChunk] = []
    buf: list[str] = []
    buf_len = 0

    def _flush(part_idx: int) -> None:
        if not buf:
            return
        content = "\n".join(buf)
        chunk_id = base_id if part_idx == 1 else f"{base_id}-{part_idx}"
        chunk_title = title if part_idx == 1 else f"{title} (Part {part_idx})"
        chunks.append(
            WebsiteChunk(
                id=chunk_id,
                section=section,
                title=chunk_title,
                anchor=anchor,
                source_file=source_file,
                keywords=list(keywords),
                content=content,
            )
        )

    part = 1
    for item in items:
        if buf and buf_len + len(item) + 1 > max_chars:
            _flush(part)
            part += 1
            # Carry the last item as lightweight 1-sentence overlap for continuity
            overlap = buf[-1] if len(buf[-1]) < 240 else ""
            buf = [overlap] if overlap else []
            buf_len = len(overlap)
        buf.append(item)
        buf_len += len(item) + 1

    _flush(part)
    return chunks


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:64] or "chunk"


def extract_website_chunks(frontend_src: Path | None = None) -> list[WebsiteChunk]:
    """Parse all configured website files under ``frontend/src`` into RAG chunks."""
    src_root = frontend_src or DEFAULT_FRONTEND_SRC
    all_chunks: list[WebsiteChunk] = []

    for spec in WEBSITE_SOURCE_SPECS:
        file_path = src_root / spec.rel_path
        if not file_path.is_file():
            continue
        raw_source = file_path.read_text(encoding="utf-8")

        if spec.mode == "jsx_sections" and spec.section_markers:
            # Locate marker positions and slice the file into logical sections
            located: list[tuple[int, str, str, str, tuple[str, ...]]] = []
            for marker, section, title, anchor, keywords in spec.section_markers:
                pos = raw_source.find(marker)
                if pos != -1:
                    located.append((pos, section, title, anchor, keywords))
            located.sort(key=lambda item: item[0])

            for idx, (start, section, title, anchor, keywords) in enumerate(located):
                end = located[idx + 1][0] if idx + 1 < len(located) else len(raw_source)
                segment = raw_source[start:end]
                extracted = (
                    _extract_ts_strings(segment)
                    if spec.rel_path.endswith(".ts")
                    else _extract_jsx_text(segment)
                )
                base_id = f"{_slugify(Path(spec.rel_path).stem)}-{_slugify(title)}"
                all_chunks.extend(
                    _split_into_chunks(
                        extracted,
                        base_id=base_id,
                        section=section,
                        title=title,
                        anchor=anchor,
                        source_file=f"frontend/src/{spec.rel_path}",
                        keywords=keywords,
                    )
                )
        elif spec.mode == "ts_data":
            extracted = _extract_ts_strings(raw_source)
            base_id = f"{_slugify(Path(spec.rel_path).stem)}-{_slugify(spec.title)}"
            all_chunks.extend(
                _split_into_chunks(
                    extracted,
                    base_id=base_id,
                    section=spec.section,
                    title=spec.title,
                    anchor=spec.anchor,
                    source_file=f"frontend/src/{spec.rel_path}",
                    keywords=spec.keywords,
                )
            )
        else:
            extracted = _extract_jsx_text(raw_source)
            base_id = f"{_slugify(Path(spec.rel_path).stem)}-{_slugify(spec.title)}"
            all_chunks.extend(
                _split_into_chunks(
                    extracted,
                    base_id=base_id,
                    section=spec.section,
                    title=spec.title,
                    anchor=spec.anchor,
                    source_file=f"frontend/src/{spec.rel_path}",
                    keywords=spec.keywords,
                )
            )

    return all_chunks


def build_and_save_website_index(
    *,
    frontend_src: Path | None = None,
    output_path: Path | None = None,
    embeddings_by_id: dict[str, list[float]] | None = None,
    embedding_model: str | None = None,
) -> dict:
    """Build the website RAG index JSON and persist it to disk."""
    target = output_path or WEBSITE_RAG_INDEX_PATH
    chunks = extract_website_chunks(frontend_src)

    serialized_chunks: list[dict] = []
    for chunk in chunks:
        record = chunk.to_dict()
        if embeddings_by_id and chunk.id in embeddings_by_id:
            record["embedding"] = embeddings_by_id[chunk.id]
        serialized_chunks.append(record)

    payload = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "chunk_count": len(serialized_chunks),
        "embedding_model": embedding_model or None,
        "sections": sorted({c.section for c in chunks}),
        "chunks": serialized_chunks,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
