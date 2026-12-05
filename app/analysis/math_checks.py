"""Deterministic math / unit checks for student answer text (Decimal-based)."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation, getcontext
from typing import Any

getcontext().prec = 28

# Length conversions to metres.
_TO_METRES = {
    "mm": Decimal("0.001"),
    "cm": Decimal("0.01"),
    "m": Decimal("1"),
    "km": Decimal("1000"),
}

_UNIT_EQ_RE = re.compile(
    r"(?P<a>\d+(?:\.\d+)?)\s*(?P<ua>mm|cm|m|km)\s*"
    r"(?:=|≈|~)\s*"
    r"(?P<b>\d+(?:\.\d+)?)\s*(?P<ub>mm|cm|m|km)",
    re.IGNORECASE,
)

_PRODUCT_RE = re.compile(
    r"(?P<a>-?\d+(?:\.\d+)?)\s*[×x\*]\s*(?P<b>-?\d+(?:\.\d+)?)\s*"
    r"(?:=|≈)\s*(?P<c>-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_MOF_LINE_RE = re.compile(
    r"(?:MOF|MOR|moment)[^\n=]{0,40}=\s*(?P<a>-?\d+(?:\.\d+)?)\s*[×x\*]\s*(?P<b>-?\d+(?:\.\d+)?)"
    r"(?:\s*(?:=|≈)\s*(?P<c>-?\d+(?:\.\d+)?))?"
    r"(?:\s*(?P<unit>N\s*[·\.]?\s*m|Nm|N-m))?",
    re.IGNORECASE,
)

_SI_MOMENT_UNIT_RE = re.compile(r"\b(?:N\s*[·\.]?\s*m|Nm|N-m)\b", re.IGNORECASE)

_LENGTH_MENTION_RE = re.compile(
    r"(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>mm|cm|m|km)\b",
    re.IGNORECASE,
)


def _dec(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except (InvalidOperation, TypeError):
        return None


def convert_length(value: Decimal, from_unit: str, to_unit: str) -> Decimal:
    from_unit = from_unit.lower()
    to_unit = to_unit.lower()
    metres = value * _TO_METRES[from_unit]
    return metres / _TO_METRES[to_unit]


def check_unit_conversions(text: str, *, rel_tol: Decimal = Decimal("0.02")) -> list[dict[str, Any]]:
    """Flag incorrect unit equivalences written by the student (e.g. 50 cm = 5 m)."""
    findings: list[dict[str, Any]] = []
    for match in _UNIT_EQ_RE.finditer(text or ""):
        a = _dec(match.group("a"))
        b = _dec(match.group("b"))
        if a is None or b is None:
            continue
        ua = match.group("ua").lower()
        ub = match.group("ub").lower()
        expected = convert_length(a, ua, ub)
        quote = match.group(0).replace("\n", " ").strip()
        if expected == 0:
            ok = b == 0
        else:
            ok = abs(b - expected) <= abs(expected) * rel_tol
        if ok:
            findings.append(
                {
                    "ok": True,
                    "kind": "unit_conversion",
                    "evidence": quote,
                    "expected": f"{a} {ua} = {expected} {ub}",
                }
            )
            continue
        findings.append(
            {
                "ok": False,
                "kind": "unit_conversion",
                "category": "unit_conversion",
                "severity": "high",
                "description": (
                    f"Incorrect unit conversion: wrote {quote}; "
                    f"correctly {a} {ua} = {expected} {ub}."
                ),
                "evidence": quote,
                "expected": f"{a} {ua} = {expected} {ub}",
                "intervention": "Revise metric length conversions (mm/cm/m/km) before substituting into formulas.",
            }
        )
    return findings


def check_simple_products(text: str, *, rel_tol: Decimal = Decimal("0.02")) -> list[dict[str, Any]]:
    """Verify explicit a × b = c statements with Decimal arithmetic."""
    findings: list[dict[str, Any]] = []
    for match in _PRODUCT_RE.finditer(text or ""):
        a = _dec(match.group("a"))
        b = _dec(match.group("b"))
        c = _dec(match.group("c"))
        if None in (a, b, c):
            continue
        expected = a * b
        quote = match.group(0).replace("\n", " ").strip()
        if expected == 0:
            ok = c == 0
        else:
            ok = abs(c - expected) <= abs(expected) * rel_tol
        if ok:
            findings.append(
                {
                    "ok": True,
                    "kind": "arithmetic",
                    "evidence": quote,
                    "expected": str(expected),
                }
            )
            continue
        findings.append(
            {
                "ok": False,
                "kind": "arithmetic",
                "category": "arithmetic",
                "severity": "high",
                "description": (
                    f"Arithmetic error in product: wrote {quote}; "
                    f"{a} × {b} = {expected}."
                ),
                "evidence": quote,
                "expected": str(expected),
                "intervention": "Recheck multiplication and sign before stating the final answer.",
            }
        )
    return findings


def _length_conversions(text: str) -> list[tuple[Decimal, str, Decimal, str]]:
    """Return successful (from_value, from_unit, to_value, to_unit) conversions found in text."""
    out: list[tuple[Decimal, str, Decimal, str]] = []
    for match in _UNIT_EQ_RE.finditer(text or ""):
        a = _dec(match.group("a"))
        b = _dec(match.group("b"))
        if a is None or b is None:
            continue
        ua = match.group("ua").lower()
        ub = match.group("ub").lower()
        expected = convert_length(a, ua, ub)
        if expected == 0:
            ok = b == 0
        else:
            ok = abs(b - expected) <= abs(expected) * Decimal("0.02")
        if ok:
            out.append((a, ua, b, ub))
    return out


def check_unit_substitution(text: str) -> list[dict[str, Any]]:
    """Flag products that claim SI moment units but use an unconverted length.

    Classic case: student writes ``30 cm = 0.3 m`` then ``MOF = 20×30 = 600 Nm``.
    """
    findings: list[dict[str, Any]] = []
    conversions = _length_conversions(text)
    if not conversions:
        # Also catch bare length mentions paired with SI products even without an
        # explicit conversion line (weaker signal — only when product uses that value).
        mentioned: dict[str, list[tuple[Decimal, str]]] = {}
        for match in _LENGTH_MENTION_RE.finditer(text or ""):
            value = _dec(match.group("value"))
            unit = match.group("unit").lower()
            if value is None or unit == "m":
                continue
            mentioned.setdefault(str(value), []).append((value, unit))
        conversions_proxy: list[tuple[Decimal, str, Decimal, str]] = []
        for value, unit in (item for items in mentioned.values() for item in items):
            metres = convert_length(value, unit, "m")
            conversions_proxy.append((value, unit, metres, "m"))
        conversions = conversions_proxy

    non_metre_values = {
        str(from_value): (from_value, from_unit, to_value, to_unit)
        for from_value, from_unit, to_value, to_unit in conversions
        if from_unit != "m"
    }
    if not non_metre_values:
        return findings

    product_patterns = [_MOF_LINE_RE, _PRODUCT_RE]
    seen_quotes: set[str] = set()
    for pattern in product_patterns:
        for match in pattern.finditer(text or ""):
            a_raw = match.group("a")
            b_raw = match.group("b")
            a = _dec(a_raw)
            b = _dec(b_raw)
            if a is None or b is None:
                continue
            quote = match.group(0).replace("\n", " ").strip()
            if quote in seen_quotes:
                continue
            unit_claim = ""
            if "unit" in match.re.groupindex and match.group("unit"):
                unit_claim = match.group("unit")
            elif _SI_MOMENT_UNIT_RE.search(quote) or _SI_MOMENT_UNIT_RE.search(
                text[match.end() : match.end() + 12]
            ):
                unit_claim = "Nm"
            # Require SI moment unit context for substitution check.
            window = text[max(0, match.start() - 40) : match.end() + 20]
            if not unit_claim and not _SI_MOMENT_UNIT_RE.search(window):
                # Still flag MOF/MOR/moment lines even without explicit Nm.
                if pattern is not _MOF_LINE_RE:
                    continue
                unit_claim = "Nm"

            for factor_raw, factor in ((a_raw, a), (b_raw, b)):
                key = str(factor).rstrip("0").rstrip(".") if "." in str(factor) else str(factor)
                # Normalize keys: Decimal('30') -> '30'
                alt_key = str(factor)
                conv = non_metre_values.get(alt_key) or non_metre_values.get(key)
                if not conv:
                    # Also match integer string forms from the raw capture.
                    conv = non_metre_values.get(str(factor_raw).strip())
                if not conv:
                    continue
                from_value, from_unit, to_value, to_unit = conv
                if to_unit != "m":
                    continue
                other = b if factor == a else a
                expected_product = other * to_value
                c = None
                if "c" in match.re.groupindex and match.groupdict().get("c"):
                    c = _dec(match.group("c"))
                # Only flag when the written product used the unconverted length
                # (and, if present, the stated result matches a×b with that length).
                if c is not None and abs(c - (a * b)) > abs(a * b) * Decimal("0.02") and a * b != 0:
                    # Arithmetic already wrong for other reasons; leave to product check.
                    continue
                if abs(factor - from_value) > Decimal("0"):
                    continue
                if abs(factor - to_value) <= abs(to_value) * Decimal("0.02") and to_value != 0:
                    continue  # already using converted value
                seen_quotes.add(quote)
                findings.append(
                    {
                        "ok": False,
                        "kind": "unit_substitution",
                        "category": "unit_conversion",
                        "severity": "high",
                        "description": (
                            f"Converted {from_value} {from_unit} to {to_value} {to_unit} but still "
                            f"used {from_value} in `{quote}` while claiming {unit_claim or 'Nm'}. "
                            f"Using the converted length gives {other} × {to_value} = {expected_product} {unit_claim or 'Nm'}."
                        ),
                        "evidence": quote,
                        "expected": f"{other} × {to_value} = {expected_product} {unit_claim or 'Nm'}",
                        "intervention": (
                            "After converting a length to metres, substitute the converted SI value "
                            "into the formula — do not reuse centimetres/millimetres in a Nm product."
                        ),
                    }
                )
                break
    return findings


def check_mof_lines(text: str, *, rel_tol: Decimal = Decimal("0.02")) -> list[dict[str, Any]]:
    """Verify MOF/MOR/moment product lines and note arithmetic when a result is stated."""
    findings: list[dict[str, Any]] = []
    for match in _MOF_LINE_RE.finditer(text or ""):
        a = _dec(match.group("a"))
        b = _dec(match.group("b"))
        if a is None or b is None:
            continue
        quote = match.group(0).replace("\n", " ").strip()
        expected = a * b
        c_raw = match.group("c") if "c" in match.re.groupindex else None
        if not c_raw:
            findings.append(
                {
                    "ok": True,
                    "kind": "mof_line",
                    "evidence": quote,
                    "expected": str(expected),
                }
            )
            continue
        c = _dec(c_raw)
        if c is None:
            continue
        if expected == 0:
            ok = c == 0
        else:
            ok = abs(c - expected) <= abs(expected) * rel_tol
        if ok:
            findings.append(
                {
                    "ok": True,
                    "kind": "mof_line",
                    "evidence": quote,
                    "expected": str(expected),
                }
            )
            continue
        findings.append(
            {
                "ok": False,
                "kind": "mof_line",
                "category": "arithmetic",
                "severity": "high",
                "description": (
                    f"Arithmetic error in moment line: wrote {quote}; "
                    f"{a} × {b} = {expected}."
                ),
                "evidence": quote,
                "expected": str(expected),
                "intervention": "Recheck the moment product F × d before stating the final answer.",
            }
        )
    return findings


def normalize_math_text(text: str) -> str:
    """Strip common Mathpix/LaTeX wrappers so unit/arithmetic regexes can match."""
    if not text:
        return ""
    cleaned = text
    cleaned = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\,|\\;|\\!|~", " ", cleaned)
    cleaned = cleaned.replace("\\times", "x").replace("\\cdot", "x")
    cleaned = re.sub(r"\$+", "", cleaned)
    cleaned = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", cleaned)
    cleaned = re.sub(r"\\left|\\right", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def scan_student_math(text: str) -> list[dict[str, Any]]:
    """Run all deterministic checks on raw student answer text."""
    normalized = normalize_math_text(text)
    findings: list[dict[str, Any]] = []
    for item in check_unit_conversions(normalized):
        item["method"] = "python_decimal_unit_conversion"
        item["input_text"] = text[:240]
        item["normalized_text"] = normalized[:240]
        findings.append(item)
    for item in check_simple_products(normalized):
        item["method"] = "python_decimal_product"
        item["input_text"] = text[:240]
        item["normalized_text"] = normalized[:240]
        findings.append(item)
    for item in check_mof_lines(normalized):
        item["method"] = "python_decimal_mof_line"
        item["input_text"] = text[:240]
        item["normalized_text"] = normalized[:240]
        findings.append(item)
    for item in check_unit_substitution(normalized):
        item["method"] = "python_decimal_unit_substitution"
        item["input_text"] = text[:240]
        item["normalized_text"] = normalized[:240]
        findings.append(item)
    return findings


def findings_to_assessment_errors(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert failed deterministic findings into AssessmentError-shaped dicts."""
    errors = []
    for item in findings:
        if item.get("ok", True):
            continue
        errors.append(
            {
                "category": item.get("category") or "arithmetic",
                "description": item.get("description") or "Deterministic math check failed.",
                "evidence": item.get("evidence") or "",
                "expected": item.get("expected") or "",
                "severity": item.get("severity") or "high",
                "intervention": item.get("intervention") or "",
                "source_ref": "deterministic_math",
            }
        )
    return errors


def _error_fingerprint(error: dict[str, Any] | Any) -> str:
    if not isinstance(error, dict):
        return str(error).strip().lower()
    evidence = str(error.get("evidence") or "").strip().lower()
    description = str(error.get("description") or error.get("error") or "").strip().lower()
    category = str(error.get("category") or "").strip().lower()
    return f"{category}|{evidence}|{description[:120]}"


def merge_calculation_errors(
    existing: list[Any] | None,
    deterministic_errors: list[dict[str, Any]] | None,
) -> list[Any]:
    """Merge LLM calculation_errors with deterministic failures; prefer deterministic detail.

    Deterministic errors are always retained. LLM errors that share the same evidence
    fingerprint are dropped in favour of the deterministic version.
    """
    det = list(deterministic_errors or [])
    llm = list(existing or [])
    det_fps = {_error_fingerprint(item) for item in det}
    det_evidence = {
        str(item.get("evidence") or "").strip().lower()
        for item in det
        if isinstance(item, dict) and item.get("evidence")
    }
    merged: list[Any] = list(det)
    for item in llm:
        fp = _error_fingerprint(item)
        if fp in det_fps:
            continue
        if isinstance(item, dict):
            evidence = str(item.get("evidence") or "").strip().lower()
            if evidence and evidence in det_evidence:
                continue
        merged.append(item)
    return merged
