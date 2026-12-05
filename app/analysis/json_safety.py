"""Math-safe, LaTeX-aware JSON parsing and serialization utilities (AcadLift V4.2).

LLMs emitting mathematical notation inside JSON strings frequently produce:
  1. Invalid JSON escape sequences such as `\\angle`, `\\frac`, `\\triangle`, `\\text`,
     `\\times`, `\\neq`, `\\theta`, `\\boxed`, `\\sqrt`, `\\pm`, `\\cdot`.
  2. Control-character corruption when valid single-char JSON escapes collide with
     LaTeX command prefixes:
       - `\\f` + `rac`  -> `\\x0crac`  (intended `\\\\frac`)
       - `\\t` + `imes` -> `\\x09imes` (intended `\\\\times`)
       - `\\t` + `ext`  -> `\\x09ext`  (intended `\\\\text`)
       - `\\t` + `heta` -> `\\x09heta` (intended `\\\\theta`)
       - `\\t` + `riangle` -> `\\x09riangle` (intended `\\\\triangle`)
       - `\\b` + `eta`  -> `\\x08eta`  (intended `\\\\beta`)
       - `\\b` + `oxed` -> `\\x08oxed` (intended `\\\\boxed`)
       - `\\r` + `ight` -> `\\x0dight` (intended `\\\\right`)
       - `\\n` + `eq`   -> `\\x0aeq`   (intended `\\\\neq`)

This module repairs ONLY malformed LaTeX escapes / control-char collisions inside
JSON strings without silently deleting mathematical notation or swallowing genuine
parse failures.
"""

from __future__ import annotations

import json
import re
from typing import Any

# LaTeX commands whose leading character collides with JSON single-char escapes (\b, \f, \n, \r, \t)
_LATEX_COLLISION_AFTER_CONTROL: dict[str, tuple[str, ...]] = {
    "\b": ("eta", "oxed", "ecause", "ar", "inom", "ig", "ot", "ullet", "egin"),
    "\f": ("rac", "orall", "lat", "rown"),
    "\n": ("eq", "ot", "u", "abla", "i", "ewline", "mid", "leq", "geq", "subset"),
    "\r": ("ight", "ho", "m", "eal", "angle", "ceil", "floor", "atio"),
    "\t": ("ext", "heta", "imes", "riangle", "herefore", "an", "au", "o", "op", "ilde", "frac", "in"),
}

_VALID_JSON_ESCAPES = set('"\\/bfnrtu')


def extract_json_object_text(raw: str) -> str:
    """Strip markdown fences and locate the outermost balanced JSON object."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()

    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model output.")

    # Walk balanced braces respecting string literals so trailing commentary is ignored
    depth = 0
    in_str = False
    escaped = False
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end < 0:
        # Fallback to last closing brace if string escaping threw off brace scan
        end = text.rfind("}")
    if end < start:
        raise ValueError("Unterminated JSON object in model output.")
    return text[start : end + 1]


def _looks_like_latex_collision(escape_char: str, rest: str) -> bool:
    """Return True when \\b/\\f/\\n/\\r/\\t is immediately followed by a LaTeX command tail."""
    ctrl_map = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    ctrl = ctrl_map.get(escape_char)
    if not ctrl:
        return False
    low = rest.lower()
    for suffix in _LATEX_COLLISION_AFTER_CONTROL.get(ctrl, ()):
        if low.startswith(suffix):
            # Ensure next char after suffix is not an alphanumeric letter continuing a normal word
            # (e.g., avoid turning "\nnotice" into "\n" + "otice", though "\neq" / "\not " / "\text{" match)
            after_idx = len(suffix)
            if after_idx >= len(low) or not low[after_idx].isalpha():
                return True
            # Allow LaTeX commands like \text{...}, \textbf, \rightarrow, \triangle
            if suffix in {"ext", "ight", "rac", "imes", "heta", "riangle", "herefore", "oxed", "egin"}:
                return True
    return False


def repair_latex_escapes_in_json(json_text: str) -> tuple[str, int]:
    """Escape raw LaTeX backslashes inside JSON string literals safely.

    Returns (repaired_json_text, repair_count).
    """
    out: list[str] = []
    in_str = False
    i = 0
    n = len(json_text)
    repairs = 0

    while i < n:
        ch = json_text[i]
        if not in_str:
            if ch == '"':
                in_str = True
            out.append(ch)
            i += 1
            continue

        # Inside a JSON string literal
        if ch == '"':
            in_str = False
            out.append(ch)
            i += 1
            continue

        if ch == "\n":
            out.append("\\n")
            repairs += 1
            i += 1
            continue
        if ch == "\r":
            out.append("\\r")
            repairs += 1
            i += 1
            continue
        if ch == "\t":
            out.append("\\t")
            repairs += 1
            i += 1
            continue

        if ch == "\\":
            if i + 1 >= n:
                out.append("\\\\")
                repairs += 1
                i += 1
                continue
            nxt = json_text[i + 1]
            if nxt == "\\":
                # Already escaped backslash — check if followed by a LaTeX command or keep as-is
                out.append("\\\\")
                i += 2
                continue
            if nxt in {'"', "/"}:
                out.append("\\" + nxt)
                i += 2
                continue
            if nxt == "u" and i + 5 < n and all(c in "0123456789abcdefABCDEF" for c in json_text[i + 2 : i + 6]):
                out.append(json_text[i : i + 6])
                i += 6
                continue
            if nxt in {"b", "f", "n", "r", "t"}:
                rest = json_text[i + 2 : i + 16]
                if _looks_like_latex_collision(nxt, rest):
                    out.append("\\\\" + nxt)
                    repairs += 1
                    i += 2
                    continue
                out.append("\\" + nxt)
                i += 2
                continue
            # Any other backslash escape (\angle, \sqrt, \circ, \pm, \cdot, \(, \), \[, \], \{, \})
            # is invalid JSON -> double the backslash to preserve the exact LaTeX token!
            out.append("\\\\" + nxt)
            repairs += 1
            i += 2
            continue

        out.append(ch)
        i += 1

    return "".join(out), repairs


def _restore_control_char_latex(value: Any) -> tuple[Any, int]:
    """Recursively repair control characters inside parsed JSON strings that came from LaTeX."""
    if isinstance(value, str):
        repairs = 0
        s = value
        for ctrl, suffixes in _LATEX_COLLISION_AFTER_CONTROL.items():
            if ctrl not in s:
                continue
            esc_letter = {"\b": "b", "\f": "f", "\n": "n", "\r": "r", "\t": "t"}[ctrl]
            for suf in suffixes:
                pat = re.compile(re.escape(ctrl) + r"(" + re.escape(suf) + r")(?![a-z])" if suf not in {"ext", "ight", "rac", "imes", "heta", "riangle", "herefore", "oxed", "egin"} else re.escape(ctrl) + r"(" + re.escape(suf) + r")", re.IGNORECASE)
                new_s, count = pat.subn(lambda m, _el=esc_letter: "\\" + _el + m.group(1), s)
                if count:
                    s = new_s
                    repairs += count
        return s, repairs

    if isinstance(value, list):
        total = 0
        out_list = []
        for item in value:
            fixed, c = _restore_control_char_latex(item)
            out_list.append(fixed)
            total += c
        return out_list, total

    if isinstance(value, dict):
        total = 0
        out_dict = {}
        for k, v in value.items():
            fk, c1 = _restore_control_char_latex(k)
            fv, c2 = _restore_control_char_latex(v)
            out_dict[fk] = fv
            total += c1 + c2
        return out_dict, total

    return value, 0


def parse_llm_json_with_diagnostics(raw: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Parse an LLM JSON response safely with math-backslash repair and explicit diagnostics."""
    diag: dict[str, Any] = {
        "ok": False,
        "repaired": False,
        "escape_repairs": 0,
        "control_char_repairs": 0,
        "error_type": None,
        "error_message": "",
    }
    try:
        candidate = extract_json_object_text(raw)
    except ValueError as exc:
        diag["error_type"] = "no_json_object"
        diag["error_message"] = str(exc)
        return None, diag

    # Attempt 1: strict json.loads + post-parse control-char LaTeX repair
    try:
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict):
            diag["error_type"] = "not_json_object"
            diag["error_message"] = f"Expected JSON object, got {type(parsed).__name__}"
            return None, diag
        fixed, ctrl_repairs = _restore_control_char_latex(parsed)
        diag["ok"] = True
        diag["control_char_repairs"] = ctrl_repairs
        diag["repaired"] = ctrl_repairs > 0
        return fixed, diag
    except json.JSONDecodeError as first_exc:
        # Attempt 2: repair unescaped LaTeX backslashes inside strings
        repaired_text, esc_repairs = repair_latex_escapes_in_json(candidate)
        try:
            parsed = json.loads(repaired_text)
            if not isinstance(parsed, dict):
                diag["error_type"] = "not_json_object"
                diag["error_message"] = f"Expected JSON object, got {type(parsed).__name__}"
                return None, diag
            fixed, ctrl_repairs = _restore_control_char_latex(parsed)
            diag["ok"] = True
            diag["repaired"] = True
            diag["escape_repairs"] = esc_repairs
            diag["control_char_repairs"] = ctrl_repairs
            return fixed, diag
        except json.JSONDecodeError as second_exc:
            # Attempt 3: strip trailing commas before } or ] (common LLM slip)
            cleaned = re.sub(r",\s*([}\]])", r"\1", repaired_text)
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    fixed, ctrl_repairs = _restore_control_char_latex(parsed)
                    diag["ok"] = True
                    diag["repaired"] = True
                    diag["escape_repairs"] = esc_repairs
                    diag["control_char_repairs"] = ctrl_repairs
                    return fixed, diag
            except json.JSONDecodeError:
                pass
            diag["error_type"] = "json_decode_error"
            diag["error_message"] = f"{first_exc}; after repair: {second_exc}"
            return None, diag


def safe_parse_llm_json(raw: str) -> dict[str, Any]:
    """Drop-in math-safe replacement for strict json.loads on LLM outputs."""
    parsed, diag = parse_llm_json_with_diagnostics(raw)
    if parsed is None:
        raise ValueError(f"LLM JSON parse failed ({diag['error_type']}): {diag['error_message']}")
    return parsed
