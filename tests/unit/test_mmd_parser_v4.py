"""Unit tests for Stage A0: structured MMD parser, Unicode/ID normalization, and asset typing."""

from __future__ import annotations

import pytest

from app.analysis.mmd_parser import (
    clean_multiline_identifier,
    extract_math_expressions,
    normalize_unicode_preserving_math,
    parse_identifier,
    parse_image_reference,
    parse_mmd_ast,
    reconstruct_document,
)


@pytest.mark.parametrize(
    ("raw", "active_parent", "expected_canon", "expected_kind"),
    [
        ("Question-1", None, "1", "parent"),
        ("Question 1", None, "1", "parent"),
        ("Q1", None, "1", "parent"),
        ("Q1)", None, "1", "parent"),
        ("Q1.", None, "1", "parent"),
        ("1)", None, "1", "parent"),
        ("Q7）", None, "7", "parent"),
        ("Q\n4", None, "4", "parent"),
        (r"\item[Q4)]", None, "4", "parent"),
        ("a）", "7", "7.a", "sub"),
        ("(a)", "6", "6.a", "sub"),
        ("i)", "1", "1.i", "sub"),
        ("iii)", "1", "1.iii", "sub"),
        ("1) i)", None, "1.i", "compound"),
        ("3.a.i", None, "3.a.i", "compound"),
        ("Section A", None, "SA", "section"),
    ],
)
def test_identifier_normalization_matrix(
    raw: str,
    active_parent: str | None,
    expected_canon: str,
    expected_kind: str,
) -> None:
    parsed = parse_identifier(raw, active_parent=active_parent)
    assert parsed.canonical_id == expected_canon
    assert parsed.kind == expected_kind


def test_unicode_normalization_preserves_math_and_units() -> None:
    raw = r"Q7）Heat \(= 0.9 \mathrm{~J} \mathrm{gm}^{-1} \mathrm{~K}^{-1}\) at -14° C，Len2＇s law．"
    norm = normalize_unicode_preserving_math(raw)
    assert "Q7)" in norm
    assert r"\(= 0.9 \mathrm{~J} \mathrm{gm}^{-1} \mathrm{~K}^{-1}\)" in norm
    assert "-14° C" in norm
    assert "Len2's law." in norm
    assert "）" not in norm
    assert "＇" not in norm
    assert extract_math_expressions(raw) == [r"\(= 0.9 \mathrm{~J} \mathrm{gm}^{-1} \mathrm{~K}^{-1}\)"]


def test_nested_latex_tabular_and_itemize_ast_parsing() -> None:
    mmd = r"""
\section*{Physics Exam}
\begin{tabular}[t]{|l|l|l|}
\hline
\begin{tabular}[t]{l}
Q \\
4
\end{tabular} &
\begin{tabular}[t]{l}
Line one with \(a + b = c\) \\
Line two
\end{tabular} & 2 \\
\hline
\begin{tabular}[t]{l}
Q \\
5
\end{tabular} & With reference to motor:
\begin{itemize}
\item[a)] Principle
\item[b)] Split rings
\end{itemize} & 2 \\
\hline
\end{tabular}
"""
    root, warnings = parse_mmd_ast(mmd)
    assert warnings == []
    tables = [n for n in root.children if n.kind == "table"]
    assert len(tables) == 1
    assert len(tables[0].children) == 2  # 2 outer rows despite nested tabular \\ breaks!
    assert len(tables[0].children[0].children) == 3  # 3 columns
    assert clean_multiline_identifier(tables[0].children[0].children[0].text) == r"\begin{tabular}[t]{l} Q 4 \end{tabular}" or "4" in tables[0].children[0].children[0].text

    doc = reconstruct_document(
        document_id="test_doc",
        document_type="question_paper",
        mmd_text=mmd,
    )
    table_rows = [b for b in doc.blocks if b.block_type == "table_row"]
    assert len(table_rows) == 2
    assert clean_multiline_identifier(table_rows[0].structural_context["cells"][0]) == "Q4"
    assert table_rows[0].structural_context["cells"][2] == "2"
    assert len(table_rows[1].structural_context["cell_lists"][1]) == 2


def test_mathpix_cdn_and_local_image_ref_canonicalization() -> None:
    cdn = r"https://cdn.mathpix.com/cropped/397f336c-18c9-4eaf-a546-c94dba9a7691-2.jpg?height=911\&width=950\&top_left_y=713\&top_left_x=1423"
    local = "./images/397f336c-18c9-4eaf-a546-c94dba9a7691-2_911_950_713_1423.jpg"
    p_cdn = parse_image_reference(cdn)
    p_loc = parse_image_reference(local)
    assert p_cdn.canonical_name == p_loc.canonical_name == "397f336c-18c9-4eaf-a546-c94dba9a7691-2_911_950_713_1423.jpg"
    assert p_cdn.page_number == p_loc.page_number == 2
    assert p_cdn.bounding_box is not None
    assert p_cdn.bounding_box.top_left_x == 1423.0
    assert p_cdn.bounding_box.top_left_y == 713.0
    assert p_cdn.bounding_box.width == 950.0
    assert p_cdn.bounding_box.height == 911.0


def test_unclosed_latex_environment_handled_safely() -> None:
    mmd = r"\begin{tabular}{|l|l|} \hline Q1 & Broken table without end"
    root, warnings = parse_mmd_ast(mmd)
    assert root.children
    assert any("Unclosed" in w for w in warnings)


def test_image_asset_role_classification_in_question_table() -> None:
    mmd = r"""
Question-1
\begin{tabular}[t]{|l|l|l|}
\hline ![](./images/abc-1_156_148_1546_209.jpg) &
\begin{tabular}[t]{l}
Pattern of field is \\
(a)![](./images/abc-1_179_357_1585_535.jpg) \\
(b)![](./images/abc-1_259_280_1508_1243.jpg)
\end{tabular} & 1 \\
\hline
\end{tabular}
"""
    doc = reconstruct_document(
        document_id="q_roles",
        document_type="question_paper",
        mmd_text=mmd,
    )
    roles = {a.storage_reference.split("/")[-1]: a.asset_role for a in doc.image_assets}
    assert roles["abc-1_156_148_1546_209.jpg"] == "question_identifier"
    assert roles["abc-1_179_357_1585_535.jpg"] == "mcq_graphical_option"
    assert roles["abc-1_259_280_1508_1243.jpg"] == "mcq_graphical_option"
