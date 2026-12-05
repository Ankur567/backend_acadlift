#!/usr/bin/env python3
"""Browser visualizer for script analysis.json (Gradio).

Usage (from backend/):
  python scripts/visualize_analysis.py
  python scripts/visualize_analysis.py --port 7861
  python scripts/visualize_analysis.py --file output/Priyam_class_10_physics_test-2/analysis.json
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import plotly.graph_objects as go

BACKEND_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_ROOT / "output"
REPO_ROOT = BACKEND_ROOT


STATUS_COLORS = {
    "strong": "#1a7f4b",
    "partial": "#c47f17",
    "weak": "#b42318",
    "uncertain": "#667085",
}

SEVERITY_COLORS = {
    "high": "#b42318",
    "medium": "#c47f17",
    "low": "#667085",
}


def _escape(text: Any) -> str:
    return html.escape("" if text is None else str(text))


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in (
            "description",
            "misconception",
            "why",
            "text",
            "summary",
            "issue",
            "gap",
            "difficulty",
            "skill",
            "understanding",
            "error",
        ):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                return item
            if isinstance(item, dict):
                nested = _as_text(item)
                if nested:
                    return nested
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        parts = [_as_text(item) for item in value]
        return "; ".join(p for p in parts if p)
    return str(value)


def _discover_analysis_files() -> list[str]:
    if not OUTPUT_DIR.is_dir():
        return []
    paths = sorted(OUTPUT_DIR.glob("*/analysis.json"))
    return [str(p.relative_to(REPO_ROOT)) for p in paths]


def _load_payload(
    file_obj: Any,
    pasted: str,
    discovered: str | None,
) -> tuple[dict[str, Any] | None, str]:
    candidates: list[tuple[str, str]] = []

    if file_obj is not None:
        path = Path(getattr(file_obj, "name", None) or str(file_obj))
        if path.is_file():
            candidates.append((path.read_text(encoding="utf-8"), f"file:{path.name}"))

    pasted_clean = (pasted or "").strip()
    if pasted_clean:
        candidates.append((pasted_clean, "paste"))

    if discovered:
        path = Path(discovered)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if path.is_file():
            candidates.append((path.read_text(encoding="utf-8"), f"discovered:{path.name}"))

    if not candidates:
        return None, "Provide a JSON file, paste JSON, or pick a discovered analysis.json."

    text, source = candidates[0]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON ({source}): {exc}"

    if not isinstance(data, dict):
        return None, "Top-level JSON must be an object."
    return data, f"Loaded from {source}"


def _questions(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = data.get("questions") or []
    return [q for q in raw if isinstance(q, dict)]


def _error_items(question: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for key in ("concept_errors", "calculation_errors"):
        for item in question.get(key) or []:
            if isinstance(item, dict):
                items.append(
                    {
                        "category": item.get("category") or "reasoning",
                        "description": item.get("description")
                        or item.get("error")
                        or item.get("message")
                        or "",
                        "evidence": item.get("evidence") or "",
                        "expected": item.get("expected") or "",
                        "severity": item.get("severity") or "medium",
                        "source_ref": item.get("source_ref") or "",
                        "intervention": item.get("intervention") or "",
                        "bucket": key,
                    }
                )
            else:
                items.append(
                    {
                        "category": "reasoning",
                        "description": str(item),
                        "evidence": "",
                        "expected": "",
                        "severity": "medium",
                        "source_ref": "",
                        "intervention": "",
                        "bucket": key,
                    }
                )
    return items


def _status_badge(status: str) -> str:
    color = STATUS_COLORS.get(status, STATUS_COLORS["uncertain"])
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f'background:{color};color:#fff;font-size:12px;font-weight:600;'
        f'text-transform:uppercase;letter-spacing:0.04em">{_escape(status)}</span>'
    )


def _pill(text: str, bg: str = "#eef2f6", fg: str = "#344054") -> str:
    return (
        f'<span style="display:inline-block;padding:2px 8px;margin:2px 4px 2px 0;'
        f'border-radius:6px;background:{bg};color:{fg};font-size:12px">'
        f"{_escape(text)}</span>"
    )


def _section(title: str, body: str) -> str:
    if not body.strip():
        return ""
    return (
        f'<div style="margin:14px 0 8px;font-size:13px;font-weight:700;'
        f'color:#101828;text-transform:uppercase;letter-spacing:0.03em">'
        f"{_escape(title)}</div>{body}"
    )


def _bullets(items: list[str]) -> str:
    cleaned = [i for i in items if i and str(i).strip()]
    if not cleaned:
        return ""
    lis = "".join(f"<li style='margin:4px 0'>{_escape(i)}</li>" for i in cleaned)
    return f"<ul style='margin:4px 0 8px 18px;padding:0;color:#344054'>{lis}</ul>"


def _kv_rows(rows: list[tuple[str, str]]) -> str:
    parts = []
    for label, value in rows:
        if not value:
            continue
        parts.append(
            f"<div style='display:grid;grid-template-columns:140px 1fr;gap:8px;"
            f"margin:6px 0;font-size:13px'>"
            f"<div style='color:#667085;font-weight:600'>{_escape(label)}</div>"
            f"<div style='color:#101828;white-space:pre-wrap'>{_escape(value)}</div>"
            f"</div>"
        )
    return "".join(parts)


def build_overview_html(data: dict[str, Any]) -> str:
    questions = _questions(data)
    status_counts: dict[str, int] = {"strong": 0, "partial": 0, "weak": 0, "uncertain": 0}
    error_n = 0
    review_n = 0
    for q in questions:
        status = str(q.get("status") or "uncertain").lower()
        if status not in status_counts:
            status = "uncertain"
        status_counts[status] += 1
        error_n += len(_error_items(q))
        if q.get("needs_teacher_review"):
            review_n += 1

    chips = "".join(
        _pill(f"{k}: {v}", bg=STATUS_COLORS[k], fg="#fff")
        for k, v in status_counts.items()
        if v
    )

    meta_rows = _kv_rows(
        [
            ("Source", str(data.get("source_dir") or "")),
            ("Student", str(data.get("student_name") or "—")),
            ("Subject", str(data.get("subject_guess") or "—")),
            ("Model", str(data.get("model_id") or data.get("model_key") or "—")),
            ("Routing", str(data.get("routing") or "—")),
            (
                "Est. cost",
                f"${float(data['estimated_cost_usd']):.4f}"
                if data.get("estimated_cost_usd") is not None
                else "",
            ),
            ("Questions", str(len(questions))),
            ("Errors flagged", str(error_n)),
            ("Teacher review", str(review_n)),
        ]
    )

    summary = _as_text(data.get("summary"))
    summary_block = ""
    if summary:
        summary_block = (
            f"<div style='margin-top:12px;padding:12px 14px;background:#f8fafc;"
            f"border-left:3px solid #1570ef;border-radius:4px;color:#101828;"
            f"font-size:14px;line-height:1.5'>{_escape(summary)}</div>"
        )

    return (
        f"<div style='font-family:ui-sans-serif,system-ui,sans-serif'>"
        f"<div style='margin-bottom:10px'>{chips}</div>"
        f"{meta_rows}{summary_block}</div>"
    )


def build_status_chart(data: dict[str, Any]) -> go.Figure:
    questions = _questions(data)
    counts = {"strong": 0, "partial": 0, "weak": 0, "uncertain": 0}
    for q in questions:
        status = str(q.get("status") or "uncertain").lower()
        if status not in counts:
            status = "uncertain"
        counts[status] += 1

    labels = [k for k, v in counts.items() if v]
    values = [counts[k] for k in labels]
    colors = [STATUS_COLORS[k] for k in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                marker=dict(colors=colors),
                textinfo="label+value",
            )
        ]
    )
    fig.update_layout(
        title="Question status",
        margin=dict(l=10, r=10, t=40, b=10),
        height=280,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_error_chart(data: dict[str, Any]) -> go.Figure:
    tallies: dict[str, int] = {}
    for q in _questions(data):
        for err in _error_items(q):
            cat = str(err.get("category") or "reasoning")
            tallies[cat] = tallies.get(cat, 0) + 1

    if not tallies:
        fig = go.Figure()
        fig.update_layout(
            title="Error categories (none)",
            height=280,
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    cats = sorted(tallies, key=tallies.get, reverse=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=cats,
                y=[tallies[c] for c in cats],
                marker_color="#1570ef",
                text=[tallies[c] for c in cats],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Error categories",
        height=280,
        margin=dict(l=10, r=10, t=40, b=60),
        xaxis_title="",
        yaxis_title="Count",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_questions_html(data: dict[str, Any]) -> str:
    questions = _questions(data)
    if not questions:
        return "<p style='color:#667085'>No questions in this JSON.</p>"

    blocks: list[str] = []
    for q in questions:
        number = _escape(q.get("number") or "?")
        status = str(q.get("status") or "uncertain").lower()
        conf = q.get("assessment_confidence")
        conf_txt = f"{float(conf):.0%}" if isinstance(conf, (int, float)) else "—"
        topics = q.get("topics") or []
        topic_pills = "".join(_pill(t) for t in topics if t)

        header = (
            f"<div style='display:flex;flex-wrap:wrap;align-items:center;gap:10px;"
            f"margin-bottom:10px'>"
            f"<div style='font-size:18px;font-weight:700;color:#101828'>Q{number}</div>"
            f"{_status_badge(status)}"
            f"<span style='color:#667085;font-size:12px'>confidence {conf_txt}</span>"
            f"{topic_pills}"
            f"{_pill('teacher review', '#fee4e2', '#b42318') if q.get('needs_teacher_review') else ''}"
            f"</div>"
        )

        body = _kv_rows(
            [
                ("Question", _as_text(q.get("question_text"))),
                ("Answer (raw)", _as_text(q.get("answer_text_raw") or q.get("answer_text"))),
                ("Verified OCR", _as_text(q.get("verified_transcription"))),
                ("Interpreted", _as_text(q.get("interpreted_meaning") or q.get("answer_interpretation"))),
                ("Answer state", _as_text(q.get("answer_state"))),
                ("Pages", ", ".join(str(p) for p in (q.get("page_numbers") or []))),
                ("Feedback", _as_text(q.get("feedback"))),
            ]
        )

        concept_ok = _bullets([_as_text(x) for x in (q.get("concept_ok") or [])])
        demonstrated = _bullets(
            [_as_text(x) for x in (q.get("concepts_demonstrated") or [])]
        )

        err_html_parts = []
        for err in _error_items(q):
            sev = str(err.get("severity") or "medium").lower()
            sev_color = SEVERITY_COLORS.get(sev, SEVERITY_COLORS["medium"])
            err_html_parts.append(
                f"<div style='border:1px solid #eaecf0;border-radius:8px;padding:10px;"
                f"margin:8px 0;background:#fff'>"
                f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px'>"
                f"{_pill(err.get('category') or 'reasoning', '#eff8ff', '#175cd3')}"
                f"{_pill(sev, sev_color, '#fff')}"
                f"{_pill(err.get('bucket') or '', '#f2f4f7', '#475467')}"
                f"</div>"
                f"<div style='font-size:13px;color:#101828;margin-bottom:4px'>"
                f"{_escape(err.get('description'))}</div>"
                f"{_kv_rows([('Evidence', err.get('evidence') or ''), ('Expected', err.get('expected') or ''), ('Source', err.get('source_ref') or ''), ('Fix', err.get('intervention') or '')])}"
                f"</div>"
            )
        errors_block = "".join(err_html_parts)

        diagram = q.get("diagram_assessment") or {}
        diagram_block = ""
        if isinstance(diagram, dict) and any(diagram.values()):
            diagram_block = _kv_rows(
                [
                    ("Presence", _as_text(diagram.get("presence"))),
                    ("Correctness", _as_text(diagram.get("correctness"))),
                    ("Notes", _as_text(diagram.get("notes"))),
                    (
                        "Missing",
                        ", ".join(str(x) for x in (diagram.get("missing_components") or [])),
                    ),
                    (
                        "Direction errs",
                        ", ".join(str(x) for x in (diagram.get("direction_errors") or [])),
                    ),
                ]
            )

        req_parts = []
        for req in q.get("requirements") or []:
            if not isinstance(req, dict):
                continue
            assessment = str(req.get("assessment") or "")
            color = {
                "met": "#1a7f4b",
                "partially_met": "#c47f17",
                "not_met": "#b42318",
            }.get(assessment, "#667085")
            req_parts.append(
                f"<div style='padding:8px 0;border-bottom:1px solid #f2f4f7'>"
                f"<div style='font-size:13px;font-weight:600;color:#101828'>"
                f"{_escape(_as_text(req.get('requirement')))} "
                f"{_pill(assessment, color, '#fff')}</div>"
                f"{_kv_rows([('Evidence', _as_text(req.get('student_evidence'))), ('Expected', _as_text(req.get('expected_principle')))])}"
                f"</div>"
            )

        card = (
            f"<div style='border:1px solid #eaecf0;border-radius:12px;padding:16px;"
            f"margin:0 0 16px;background:#fcfcfd;font-family:ui-sans-serif,system-ui,sans-serif'>"
            f"{header}{body}"
            f"{_section('Concepts OK', concept_ok)}"
            f"{_section('Demonstrated', demonstrated)}"
            f"{_section('Errors', errors_block)}"
            f"{_section('Diagram', diagram_block)}"
            f"{_section('Requirements', ''.join(req_parts))}"
            f"</div>"
        )
        blocks.append(card)

    return "".join(blocks)


def _topic_cards(topics: list[Any], accent: str) -> str:
    parts = []
    for item in topics or []:
        if not isinstance(item, dict):
            continue
        qs = ", ".join(str(x) for x in (item.get("question_numbers") or []))
        evidence = item.get("evidence") or []
        if isinstance(evidence, list):
            ev_txt = "; ".join(_as_text(e) for e in evidence if e)
        else:
            ev_txt = _as_text(evidence)
        parts.append(
            f"<div style='border-left:3px solid {accent};padding:8px 12px;margin:8px 0;"
            f"background:#fff;border-radius:0 8px 8px 0'>"
            f"<div style='font-weight:700;color:#101828'>{_escape(_as_text(item.get('topic')))}"
            f"{(' · Q' + _escape(qs)) if qs else ''}</div>"
            f"<div style='font-size:13px;color:#344054;margin-top:4px;white-space:pre-wrap'>"
            f"{_escape(_as_text(item.get('why')))}</div>"
            f"{('<div style=\"font-size:12px;color:#667085;margin-top:4px\">' + _escape(ev_txt) + '</div>') if ev_txt else ''}"
            f"</div>"
        )
    return "".join(parts)


def _dict_list_cards(items: list[Any], label_keys: tuple[str, ...]) -> str:
    parts = []
    for item in items or []:
        if isinstance(item, str):
            parts.append(f"<li>{_escape(item)}</li>")
            continue
        if not isinstance(item, dict):
            parts.append(f"<li>{_escape(str(item))}</li>")
            continue
        text = ""
        for key in label_keys:
            if key in item:
                text = _as_text(item.get(key))
                break
        if not text:
            text = _as_text(item)
        parts.append(f"<li>{_escape(text)}</li>")
    if not parts:
        return ""
    return f"<ul style='margin:4px 0 8px 18px;padding:0;color:#344054'>{''.join(parts)}</ul>"


def build_profile_html(data: dict[str, Any]) -> str:
    strengths = _topic_cards(data.get("strength_topics") or [], "#1a7f4b")
    weaknesses = _topic_cards(data.get("weakness_topics") or [], "#b42318")

    misconceptions = []
    for item in data.get("misconceptions") or []:
        if not isinstance(item, dict):
            misconceptions.append(_as_text(item))
            continue
        topic = _as_text(item.get("topic"))
        desc = _as_text(item.get("description"))
        qs = ", ".join(str(x) for x in (item.get("question_numbers") or []))
        misconceptions.append(
            f"{topic}: {desc}" + (f" (Q{qs})" if qs else "")
        )

    calc_vs = data.get("calculation_vs_concept") or {}
    calc_block = ""
    if isinstance(calc_vs, dict) and calc_vs:
        chunks = []
        for key, title in (
            ("conceptual_issues", "Conceptual"),
            ("calculation_issues", "Calculation"),
            ("presentation_issues", "Presentation"),
        ):
            items = calc_vs.get(key) or []
            lines = [_as_text(x) for x in items]
            body = _bullets(lines)
            if body:
                chunks.append(_section(title, body))
        calc_block = "".join(chunks)

    interventions = data.get("recommended_interventions") or data.get("recommendations") or []
    interventions_txt = [
        _as_text(x) if not isinstance(x, str) else x for x in interventions
    ]
    caveats = [_as_text(x) if not isinstance(x, str) else x for x in (data.get("caveats") or [])]

    summary = _as_text(data.get("summary"))
    summary_html = ""
    if summary:
        summary_html = (
            '<p style="color:#101828;line-height:1.5">'
            f"{_escape(summary)}</p>"
        )

    return (
        "<div style='font-family:ui-sans-serif,system-ui,sans-serif'>"
        f"{_section('Summary', summary_html)}"
        f"{_section('Strengths', strengths)}"
        f"{_section('Weaknesses', weaknesses)}"
        f"{_section('Misconceptions', _bullets(misconceptions))}"
        f"{_section('Calculation vs concept', calc_block)}"
        f"{_section('Demonstrated understanding', _dict_list_cards(data.get('demonstrated_understanding') or [], ('understanding', 'description', 'text')))}"
        f"{_section('Conceptual gaps', _dict_list_cards(data.get('conceptual_gaps') or [], ('gap', 'description', 'text')))}"
        f"{_section('Calculation difficulties', _dict_list_cards(data.get('calculation_difficulties') or [], ('difficulty', 'description', 'text')))}"
        f"{_section('Diagram skills', _dict_list_cards(data.get('diagram_skills') or [], ('skill', 'description', 'text')))}"
        f"{_section('Interventions', _bullets(interventions_txt))}"
        f"{_section('Caveats', _bullets(caveats))}"
        "</div>"
    )


def render(
    file_obj: Any,
    pasted: str,
    discovered: str | None,
) -> tuple[str, str, go.Figure, go.Figure, str, str, str]:
    data, note = _load_payload(file_obj, pasted, discovered)
    empty_fig = go.Figure()
    empty_fig.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
    if data is None:
        msg = f"<p style='color:#b42318'>{_escape(note)}</p>"
        return msg, msg, empty_fig, empty_fig, msg, msg, "{}"

    pretty = json.dumps(data, indent=2, ensure_ascii=False)
    return (
        f"<p style='color:#027a48;font-size:13px'>{_escape(note)}</p>",
        build_overview_html(data),
        build_status_chart(data),
        build_error_chart(data),
        build_questions_html(data),
        build_profile_html(data),
        pretty,
    )


def build_app(default_file: str | None = None) -> gr.Blocks:
    discovered = _discover_analysis_files()
    default_choice = None
    if default_file:
        rel = str(Path(default_file))
        if rel not in discovered and Path(default_file).is_file():
            # keep absolute/relative path selectable via paste/upload; prefer match
            for item in discovered:
                if Path(item).name == Path(default_file).name and Path(default_file).parent.name in item:
                    default_choice = item
                    break
        elif rel in discovered:
            default_choice = rel
        elif discovered:
            # try match by folder name
            for item in discovered:
                if Path(default_file).resolve() == (REPO_ROOT / item).resolve():
                    default_choice = item
                    break

    if default_choice is None and discovered:
        # Prefer test-2 if present, else first
        for item in discovered:
            if "test-2" in item:
                default_choice = item
                break
        if default_choice is None:
            default_choice = discovered[0]

    with gr.Blocks(title="Analysis JSON Visualizer") as demo:
        gr.Markdown(
            "# Script analysis visualizer\n"
            "Upload or paste an `analysis.json`, or pick one from `backend/output/`."
        )
        with gr.Row():
            file_in = gr.File(label="Upload analysis.json", file_types=[".json"])
            discovered_dd = gr.Dropdown(
                label="Or pick from backend/output",
                choices=discovered,
                value=default_choice,
                allow_custom_value=False,
            )
        pasted = gr.Textbox(
            label="Or paste JSON",
            lines=8,
            placeholder='{"questions": [...], "strength_topics": [...], ...}',
        )
        load_btn = gr.Button("Visualize", variant="primary")
        status = gr.HTML()

        with gr.Tab("Overview"):
            overview = gr.HTML()
            with gr.Row():
                status_chart = gr.Plot()
                error_chart = gr.Plot()
        with gr.Tab("Questions"):
            questions = gr.HTML()
        with gr.Tab("Learning profile"):
            profile = gr.HTML()
        with gr.Tab("Raw JSON"):
            raw = gr.Code(language="json", interactive=False)

        load_btn.click(
            fn=render,
            inputs=[file_in, pasted, discovered_dd],
            outputs=[status, overview, status_chart, error_chart, questions, profile, raw],
        )
        discovered_dd.change(
            fn=render,
            inputs=[file_in, pasted, discovered_dd],
            outputs=[status, overview, status_chart, error_chart, questions, profile, raw],
        )

        if default_choice:
            demo.load(
                fn=lambda: render(None, "", default_choice),
                inputs=None,
                outputs=[status, overview, status_chart, error_chart, questions, profile, raw],
            )

    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Visualize analysis.json in the browser")
    parser.add_argument("--file", help="Optional analysis.json to open on launch")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)

    default_file = args.file
    if default_file is None:
        preferred = OUTPUT_DIR / "Priyam_class_10_physics_test-2" / "analysis.json"
        if preferred.is_file():
            default_file = str(preferred.relative_to(REPO_ROOT))

    app = build_app(default_file=default_file)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
