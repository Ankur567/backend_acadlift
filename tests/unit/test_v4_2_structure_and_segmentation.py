"""Comprehensive unit, generalization, and regression tests for AcadLift V4.2 Phase 1.

Covers:
  - Universal examination structure recognition (sections, uppercase/lowercase MCQs vs
    genuine subquestions, horizontal MCQs, section marks inheritance, optional choice
    groups, repeated numbering across sections, section boundary termination,
    diagram-dependent proofs, corrupted math question OCR flagging).
  - Marks reconciliation fail-safe (`not_verifiable` when computed is None).
  - Mathematical answer segmentation (tabular headers, continuation cover sheets,
    ambiguous Roman `II` vs valid `Q11`, `<smiles>` modality anomaly, evidence-preserving
    split/merge/relabel transformations, math working extraction, MCQ label-vs-value conflict).
  - Math-safe LaTeX JSON parsing & control-character collision recovery.
  - Adaptive stage-reserved verification budget (non-starvation, concurrency safety,
    request deduplication, reservation release).
  - Mapping reliability, absence_unverified vs verified_unanswered, structural failure
    blocking authoritative learning profile, and Physics taxonomy non-leakage.
  - Real ICSE Class X Mathematics regression fixture (`Math_paper_0a6428c2`).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.analysis.answer_extractor import extract_answer_inventory
from app.analysis.answer_transforms import (
    merge_answer_blocks,
    relabel_answer_block,
    split_answer_block,
)
from app.analysis.budget_manager import AdaptiveVerificationBudget
from app.analysis.curriculum_classifier import classify_question_inventory
from app.analysis.json_safety import parse_llm_json_with_diagnostics, safe_parse_llm_json
from app.analysis.mapper import map_answers_to_questions
from app.analysis.math_working_extractor import (
    extract_all_mathematical_working,
    extract_all_mcq_student_responses,
)
from app.analysis.mmd_parser import reconstruct_document
from app.analysis.pipeline_v4 import run_v4_stages_a
from app.analysis.question_extractor import extract_question_inventory
from app.analysis.schemas_v4 import (
    AnswerBlock,
    AnswerInventoryV4,
    QuestionInventoryV4,
    QuestionUnit,
)
from app.analysis.validator import build_evaluation_readiness_decision, validate_mapping

MATH_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "output" / "Math_paper_0a6428c2"


# ---------------------------------------------------------------------------
# 1. Question Structure Generalization Tests
# ---------------------------------------------------------------------------


def test_uppercase_mcq_vs_uppercase_genuine_subquestions() -> None:
    """Context-aware classifier distinguishes uppercase MCQ options from uppercase analytical subquestions."""
    mmd = r"""
\begin{tabular}{|l|l|l|}
\hline Class - X & Subject-Mathematics & F. M.- 12 \\
\hline
\end{tabular}

\section*{Section - A (5 marks each)}
Question 1:
Given a circle with centre O and chord AB:
(A) Prove that the perpendicular from the centre bisects the chord. [3]
(B) Deduce that equal chords are equidistant from the centre. [2]

\section*{Section - B (1 mark each)}
Choose the correct options:
Question 2:
What is the value of $\sin 30^\circ$?
(A) 1/2
(B) 1
(C) 0
(D) 2

Question 3:
Which of the following is prime?
(a) 4
(b) 9
(c) 11
(d) 15
"""
    qdoc = reconstruct_document(document_id="gen_q1", document_type="question_paper", mmd_text=mmd)
    qinv = extract_question_inventory(qdoc)

    assert len(qinv.sections) == 2
    assert qinv.sections[0]["section_id"] == "A"
    assert qinv.sections[0]["marks_per_question"] == 5.0
    assert qinv.sections[1]["section_id"] == "B"
    assert qinv.sections[1]["marks_per_question"] == 1.0
    assert qinv.sections[1]["question_type_hint"] == "mcq"

    by_id = {u.canonical_question_id: u for u in qinv.assessable_units}
    # Q1 uppercase (A), (B) with task verbs & marks -> genuine subquestions!
    assert "1.a" in by_id and "1.b" in by_id
    assert by_id["1.a"].question_type != "mcq"
    assert by_id["1.a"].max_marks == 3.0
    assert by_id["1.b"].max_marks == 2.0

    # Q2 uppercase (A)-(D) in MCQ section -> single MCQ unit with 4 options!
    assert "2" in by_id
    assert "2.a" not in by_id
    assert by_id["2"].question_type == "mcq"
    assert len(by_id["2"].options) == 4
    assert by_id["2"].max_marks == 1.0
    assert by_id["2"].marks_allocation_status == "section_inherited"

    # Q3 lowercase (a)-(d) -> single MCQ unit with 4 options!
    assert "3" in by_id
    assert by_id["3"].question_type == "mcq"
    assert len(by_id["3"].options) == 4


def test_horizontal_inline_mcq_options() -> None:
    """Horizontal single-line options '(A) 10  (B) 20  (C) 30  (D) 40' extract as one MCQ."""
    mmd = r"""
\section*{Section - B (1 mark each)}
Choose the correct options:
Question 1:
The LCM of 4 and 5 is:
(A) 10   (B) 20   (C) 30   (D) 40
"""
    qdoc = reconstruct_document(document_id="horiz_q", document_type="question_paper", mmd_text=mmd)
    qinv = extract_question_inventory(qdoc)
    assert len(qinv.assessable_units) == 1
    u = qinv.assessable_units[0]
    assert u.question_type == "mcq"
    assert [o.label for o in u.options] == ["a", "b", "c", "d"]
    assert [o.text_verified for o in u.options] == ["10", "20", "30", "40"]


def test_optional_attempt_any_and_internal_or_no_double_counting() -> None:
    """Section 'Attempt any 2 questions' and internal 'OR' pairs never double-count marks."""
    mmd = r"""
\begin{tabular}{|l|l|l|}
\hline Class - X & Subject-Mathematics & F. M.- 10 \\
\hline
\end{tabular}

\section*{Section - A (3 marks each)}
Attempt any 2 questions from this section:
Question 1:
Solve $x^2 - 5x + 6 = 0$.
Question 2:
Solve $x^2 - 7x + 12 = 0$.
Question 3:
Solve $x^2 - 9 = 0$.

\section*{Section - B (4 marks each)}
Question 4:
Prove Pythagoras theorem.
OR
Question 5:
Prove Basic Proportionality theorem.
"""
    qdoc = reconstruct_document(document_id="opt_q", document_type="question_paper", mmd_text=mmd)
    qinv = extract_question_inventory(qdoc)
    # Section A: attempt 2 of 3 x 3 = 6; Section B: Q4 OR Q5 -> 4; Total = 10!
    assert qinv.declared_max_marks == 10.0
    assert qinv.computed_max_marks == 10.0
    by_p = {p.canonical_question_id: p for p in qinv.parent_questions}
    assert by_p["4"].choice_group_id is not None
    assert by_p["4"].choice_group_id == by_p["5"].choice_group_id
    assert by_p["5"].is_optional is True


def test_repeated_question_numbering_across_sections_disambiguated() -> None:
    """Sections that restart numbering at Q1 get section-prefixed canonical IDs (A.1, B.1)."""
    mmd = r"""
\section*{Section - A (2 marks each)}
Question 1:
Define osmosis.
Question 2:
Define diffusion.

\section*{Section - B (3 marks each)}
Question 1:
Explain transpiration in plants.
Question 2:
Explain photosynthesis.
"""
    qdoc = reconstruct_document(document_id="rep_sec", document_type="question_paper", mmd_text=mmd)
    qinv = extract_question_inventory(qdoc)
    ids = [u.canonical_question_id for u in qinv.assessable_units]
    assert ids == ["A.1", "A.2", "B.1", "B.2"]
    assert qinv.computed_max_marks == 10.0


def test_diagram_proof_decoupled_characteristics_and_corrupted_math_flagged() -> None:
    """Diagram-dependent proof gets requires_diagram_interpretation=True and flags corrupted math OCR."""
    mmd = r"""
\section*{Section - A (3 marks each)}
Question 3:
In the given figure; O is the centre of the circle, prove that \(\boldsymbol{\angle} \boldsymbol{x} \boldsymbol{+} \boldsymbol{z} \boldsymbol{y} \boldsymbol{=} \boldsymbol{z} \boldsymbol{z}\)
![](./images/circle_q3.jpg)
"""
    qdoc = reconstruct_document(document_id="diag_q", document_type="question_paper", mmd_text=mmd)
    qinv = extract_question_inventory(qdoc)
    assert len(qinv.assessable_units) == 1
    q3 = qinv.assessable_units[0]
    ec = q3.evidence_characteristics or {}
    assert ec["response_type"] == "mathematical_proof"
    assert ec["requires_diagram_interpretation"] is True
    assert ec["requires_proof"] is True
    assert ec["question_fidelity"] == "corrupted_ocr_suspected"
    assert q3.requires_visual_verification is True


def test_marks_reconciliation_not_verifiable_when_computed_is_none() -> None:
    """Validation NEVER reports reconciled=True when computed_parent_marks is None."""
    qinv = QuestionInventoryV4(
        document_id="d1",
        declared_max_marks=20.0,
        computed_max_marks=None,
        parent_questions=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_verified="Solve x+1=2")
        ],
        assessable_units=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", question_text_verified="Solve x+1=2")
        ],
    ).seal()
    ainv = AnswerInventoryV4(
        document_id="a1",
        answers=[
            AnswerBlock(answer_id="ans_001", detected_question_label="Q1", normalized_question_label="1", answer_text_normalized="x = 1", answer_text_final="x = 1", identifier_confidence="high")
        ],
    )
    mapping = map_answers_to_questions(qinv, ainv)
    val = validate_mapping(qinv, ainv, mapping)
    assert val.marks_reconciliation.reconciled is False
    assert val.marks_reconciliation.reconciliation_status == "not_verifiable"
    assert any(w.code == "MARKS_NOT_VERIFIABLE" for w in val.warnings)


# ---------------------------------------------------------------------------
# 2. Answer Segmentation, Ambiguous Identifiers, Transforms & Math Working
# ---------------------------------------------------------------------------


def test_ambiguous_11_maps_to_subquestion_ii_or_valid_q11_by_exam_structure() -> None:
    """OCR '11)' under Q2 maps to Q2.ii when Q11 does not exist, OR to Q11 when Q11 exists and Q2.ii does not!"""
    ans_mmd = """
Question 2:
1. First part answer = 60 shares
11. Second part answer = 576
"""
    adoc = reconstruct_document(document_id="a_amb", document_type="answer_script", mmd_text=ans_mmd)
    ainv = extract_answer_inventory(adoc)
    assert len(ainv.answers) == 2
    cand_rec = ainv.answers[1].identifier_candidates or {}
    assert cand_rec.get("identifier_status") == "ambiguous"
    assert "2.ii" in cand_rec.get("candidate_question_ids", [])
    assert "11" in cand_rec.get("candidate_question_ids", [])

    # Exam A: has Q2.i and Q2.ii (NO Q11) -> maps to 2.ii!
    qinv_a = QuestionInventoryV4(
        document_id="qa",
        parent_questions=[QuestionUnit(question_id="q_2", original_question_label="Q2", canonical_question_id="2", subquestions=["2.i", "2.ii"], is_assessable=False)],
        assessable_units=[
            QuestionUnit(question_id="q_2.i", original_question_label="Q2(i)", canonical_question_id="2.i", parent_question_id="2", question_text_verified="Find shares"),
            QuestionUnit(question_id="q_2.ii", original_question_label="Q2(ii)", canonical_question_id="2.ii", parent_question_id="2", question_text_verified="Find sale proceeds"),
        ],
    ).seal()
    map_a = map_answers_to_questions(qinv_a, ainv)
    by_q_a = {u.canonical_question_id: u.answer_ids for u in map_a.mapped_units}
    assert by_q_a["2.i"] == ["ans_001"]
    assert by_q_a["2.ii"] == ["ans_002"]

    # Exam B: has Q2.i and Q11 (NO Q2.ii!) -> '11.' maps cleanly to Q11!
    qinv_b = QuestionInventoryV4(
        document_id="qb",
        parent_questions=[
            QuestionUnit(question_id="q_2", original_question_label="Q2", canonical_question_id="2", subquestions=["2.i"], is_assessable=False),
            QuestionUnit(question_id="q_11", original_question_label="Q11", canonical_question_id="11", is_assessable=True),
        ],
        assessable_units=[
            QuestionUnit(question_id="q_2.i", original_question_label="Q2(i)", canonical_question_id="2.i", parent_question_id="2", question_text_verified="Find shares"),
            QuestionUnit(question_id="q_11", original_question_label="Q11", canonical_question_id="11", question_text_verified="Find income"),
        ],
    ).seal()
    map_b = map_answers_to_questions(qinv_b, ainv)
    by_q_b = {u.canonical_question_id: u.answer_ids for u in map_b.mapped_units}
    assert by_q_b["11"] == ["ans_002"]


def test_continuation_header_and_smiles_anomaly_handling() -> None:
    """Repeated continuation cover sheets don't break parent context; <smiles> is flagged in Math but not Chemistry."""
    ans_mmd = """
Question 5:
1) Vowels = {A, E, I, O, U}, P = 5/10 = 1/2
VIDYASAGAR SHISHU NIKETAN
Pre-Annual Examination 2026-27 Date 30/10/26
Name Sample Student Roll No. 99
Subject Mathematics Paper ____
iii) Perfect square <smiles>CC1(C)CC1(C)C</smiles>
"""
    adoc = reconstruct_document(document_id="a_cont", document_type="answer_script", mmd_text=ans_mmd)
    adoc.metadata["subject_guess"] = "Mathematics"
    ainv = extract_answer_inventory(adoc)

    assert any(nb.classification == "continuation_header" for nb in ainv.non_answer_blocks)
    # Active parent Q5 survived the continuation cover sheet!
    assert [a.normalized_question_label for a in ainv.answers] == ["5.i", "5.iii"]
    assert len(ainv.answers[1].ocr_anomalies) == 1
    assert ainv.answers[1].ocr_anomalies[0]["anomaly_type"] == "chemical_smiles_in_non_chemistry"
    assert ainv.answers[1].requires_visual_verification is True

    # In Chemistry, <smiles> is NOT flagged as a non-chemistry modality anomaly!
    adoc_chem = adoc.model_copy(deep=True)
    adoc_chem.metadata["subject_guess"] = "Chemistry"
    ainv_chem = extract_answer_inventory(adoc_chem)
    assert len(ainv_chem.answers[1].ocr_anomalies) == 0


def test_evidence_preserving_split_merge_and_relabel() -> None:
    """Split, merge, and relabel create new versions while conserving 100% of source_line_ids."""
    inv = AnswerInventoryV4(
        version=1,
        document_id="a_tr",
        answers=[
            AnswerBlock(
                answer_id="ans_001",
                detected_question_label="Q6",
                normalized_question_label="6",
                answer_text_raw="Question 6 (B) 8.0%\nQuestion 7 (C) 1000",
                answer_text_normalized="(B) 8.0%\nQuestion 7 (C) 1000",
                answer_text_final="(B) 8.0%\nQuestion 7 (C) 1000",
                source_line_ids=["p6-l1", "p6-l2", "p6-l3"],
                answer_page_numbers=[6],
            )
        ],
    )
    inv2, ev_split = split_answer_block(
        inv,
        answer_id="ans_001",
        fragments=[
            {"normalized_question_label": "6", "visual_transcription": "(B) 8.0%", "source_line_ids": ["p6-l1"]},
            {"normalized_question_label": "7", "visual_transcription": "(C) ₹1000", "source_line_ids": ["p6-l2", "p6-l3"]},
        ],
        reason="Split merged MCQ block Q6+Q7.",
    )
    assert inv2.version == 2
    assert len(inv2.answers) == 2
    assert ev_split.source_evidence_preserved is True
    assert set(ev_split.source_line_ids_before) == set(ev_split.source_line_ids_after)

    inv3, ev_relabel = relabel_answer_block(
        inv2,
        answer_id=inv2.answers[1].answer_id,
        new_normalized_label="7",
        new_detected_label="Question 7",
        reason="Confirmed handwritten label.",
    )
    assert inv3.version == 3
    assert ev_relabel.operation == "relabel"

    inv4, ev_merge = merge_answer_blocks(
        inv3,
        source_answer_ids=[inv3.answers[0].answer_id, inv3.answers[1].answer_id],
        merged_label="6",
        reason="Test merge round-trip.",
    )
    assert inv4.version == 4
    assert len(inv4.answers) == 1
    assert set(inv4.answers[0].source_line_ids) == {"p6-l1", "p6-l2", "p6-l3"}
    assert ev_merge.source_evidence_preserved is True


def test_mcq_label_value_conflict_and_math_working_fidelity() -> None:
    """MCQ extractor flags label-vs-value conflicts instead of guessing; math working preserves mistakes."""
    q_mmd = r"""
\section*{Section - B (1 mark each)}
Choose the correct options:
Question 9:
What is $\angle ACB$?
(A) 55°
(B) 110°
(C) 125°
(D) 145°
"""
    qdoc = reconstruct_document(document_id="q_mcq", document_type="question_paper", mmd_text=q_mmd)
    qinv = extract_question_inventory(qdoc)

    ans = AnswerBlock(
        answer_id="ans_009",
        detected_question_label="Q9",
        normalized_question_label="9",
        answer_text_normalized="(B) 1110°",
        answer_text_final="(B) 1110°",
        content_type="mcq_choice",
    )
    mcqs = extract_all_mcq_student_responses([ans], question_inventory=qinv)
    assert len(mcqs) == 1
    assert mcqs[0].normalized_option_id == "b"
    assert mcqs[0].label_value_conflict is True
    assert mcqs[0].selection_status == "conflict_review_required"
    assert mcqs[0].requires_visual_verification is True

    math_ans = AnswerBlock(
        answer_id="ans_006",
        normalized_question_label="1.iii",
        answer_text_normalized="N = {4, 9, 16, 25}\nTotal = 4\nP(perfect square) = 4/25",
        answer_text_final="N = {4, 9, 16, 25}\nTotal = 4\nP(perfect square) = 4/25",
        content_type="mathematical_working",
    )
    work = extract_all_mathematical_working([math_ans])
    assert len(work) == 1
    assert any("{4, 9, 16, 25}" in s for s in work[0].sets_or_enumerations)
    assert work[0].final_answer_candidates[0].value_normalized == "4/25"


# ---------------------------------------------------------------------------
# 3. Math-Safe JSON Escape & Control-Character Round-Trip Tests
# ---------------------------------------------------------------------------


def test_math_safe_json_parser_handles_latex_backslashes_and_control_collisions() -> None:
    """Raw LaTeX escapes (\\angle, \\frac, \\triangle, \\times, \\theta, \\neq, \\boxed) parse with zero corruption."""
    raw_llm_json = (
        '```json\n'
        '{\n'
        '  "equation": "In \\triangle ABC, \\angle x + \\angle y = \\angle z",\n'
        '  "fraction": "\\frac{5}{25} = \\frac{1}{5} \\neq \\frac{4}{5}",\n'
        '  "product": "60 \\times \\frac{8}{100} = \\boxed{4.8}",\n'
        '  "angle": "\\theta = 50^\\circ, \\beta = 30^\\circ, \\right)",\n'
        '  "label": "\\text{shares}"\n'
        '}\n'
        '```'
    )
    parsed, diag = parse_llm_json_with_diagnostics(raw_llm_json)
    assert parsed is not None
    assert diag["ok"] is True
    assert "\\angle x + \\angle y = \\angle z" in parsed["equation"]
    assert "\\triangle ABC" in parsed["equation"]
    assert "\\frac{1}{5}" in parsed["fraction"]
    assert "\\neq" in parsed["fraction"]
    assert "\\times" in parsed["product"]
    assert "\\boxed{4.8}" in parsed["product"]
    assert "\\theta" in parsed["angle"]
    assert "\\beta" in parsed["angle"]
    assert "\\text{shares}" in parsed["label"]

    # Also verify control-char recovery even when json.loads succeeded with \f / \t / \b collisions!
    pre_corrupted = json.dumps({"expr": "\x0crac{1}{5} + \x09imes 2 + \x08eta"})
    fixed = safe_parse_llm_json(pre_corrupted)
    assert fixed["expr"] == "\\frac{1}{5} + \\times 2 + \\beta"


# ---------------------------------------------------------------------------
# 4. Adaptive Stage-Reserved Budget, Concurrency, Deduplication & Fail-Safe Gating
# ---------------------------------------------------------------------------


def test_adaptive_budget_prevents_starvation_supports_dedupe_and_concurrency() -> None:
    """Mapping ambiguity CANNOT starve reserved early_answer_pages or teacher_marks; thread-safe + deduplicated."""
    budget = AdaptiveVerificationBudget(
        question_page_count=2,
        answer_page_count=6,
        ocr_anomaly_count=1,
    )
    # Exhaust mapping_ambiguity up to its max_calls
    spent_map = 0
    for i in range(20):
        ok, _ = budget.can_spend(f"map_resolve_semantic_{i}")
        if ok:
            budget.record({"inputTokens": 100, "outputTokens": 50}, stage=f"map_resolve_semantic_{i}")
            spent_map += 1
    assert spent_map <= budget.allocations["mapping_ambiguity"].max_calls

    # Critical stages STILL have their full reserved allocations available!
    ok_early, err_early = budget.can_spend("early_page_recover_p1")
    ok_marks, err_marks = budget.can_spend("verify_header_marks_box")
    ok_q, err_q = budget.can_spend("visual_verify_q_p1")
    assert ok_early is True and err_early is None
    assert ok_marks is True and err_marks is None
    assert ok_q is True and err_q is None

    # Deduplication cache works & counts deduplicated_hits
    budget.set_cached("early_p1_key", {"page_number": 1, "ok": True})
    hit = budget.get_cached("early_p1_key", stage="early_page_recover_p1")
    assert hit == {"page_number": 1, "ok": True}
    assert budget.to_report().total_deduplicated_hits == 1

    # Concurrency safety check
    cbudget = AdaptiveVerificationBudget(question_page_count=2, answer_page_count=4, total_call_cap_override=40)
    def _worker(idx: int) -> None:
        cbudget.record({"inputTokens": 10, "outputTokens": 5}, stage="final_recovery", image_count=1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(16)))
    rep = cbudget.to_report()
    assert rep.total_calls_used == 16
    assert rep.total_input_tokens == 160
    assert rep.total_images_sent == 16


def test_unmapped_answers_never_produce_verified_unanswered_and_block_profile() -> None:
    """High unresolved substantive blocks -> absence_unverified + publish_learning_profile=False."""
    qinv = QuestionInventoryV4(
        document_id="qg",
        declared_max_marks=6.0,
        computed_max_marks=6.0,
        parent_questions=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", max_marks=3.0),
            QuestionUnit(question_id="q_2", original_question_label="Q2", canonical_question_id="2", max_marks=3.0),
        ],
        assessable_units=[
            QuestionUnit(question_id="q_1", original_question_label="Q1", canonical_question_id="1", max_marks=3.0, question_text_verified="Find area of circle"),
            QuestionUnit(question_id="q_2", original_question_label="Q2", canonical_question_id="2", max_marks=3.0, question_text_verified="Find volume of cone"),
        ],
    ).seal()
    ainv = AnswerInventoryV4(
        document_id="ag",
        answers=[
            AnswerBlock(answer_id="ans_001", detected_question_label="99", normalized_question_label="99", answer_text_normalized="Unmapped math work 1", answer_text_final="Unmapped math work 1", identifier_confidence="low"),
            AnswerBlock(answer_id="ans_002", detected_question_label="98", normalized_question_label="98", answer_text_normalized="Unmapped math work 2", answer_text_final="Unmapped math work 2", identifier_confidence="low"),
        ],
    )
    mapping = map_answers_to_questions(qinv, ainv)
    assert len(mapping.unmapped_answers) == 2
    for mu in mapping.mapped_units:
        assert mu.answer_presence_state == "absence_unverified"
        assert mu.confidence_indicator == "low"
        assert mu.requires_review is True

    val = validate_mapping(qinv, ainv, mapping)
    assert any(e.code == "HIGH_UNMAPPED_SUBSTANTIVE_ANSWERS" for e in val.errors)
    decision = build_evaluation_readiness_decision(questions=qinv, answers=ainv, mapping=mapping, validation=val)
    assert decision.evaluation_readiness == "blocked_structural_failure"
    assert decision.publish_learning_profile is False


# ---------------------------------------------------------------------------
# 5. Real ICSE Class X Mathematics Regression Fixture (`Math_paper_0a6428c2`)
# ---------------------------------------------------------------------------


def test_mathematics_regression_fixture_structure_segmentation_and_no_physics_leakage() -> None:
    """Offline end-to-end Stage A0–A4 regression on real ICSE Class X Mathematics fixture."""
    assert MATH_FIXTURE_DIR.is_dir(), f"Missing fixture: {MATH_FIXTURE_DIR}"
    q_mmd = next((MATH_FIXTURE_DIR / "questions" / "mmd").rglob("*.mmd")).read_text(encoding="utf-8")
    a_mmd = next((MATH_FIXTURE_DIR / "answers" / "mmd").rglob("*.mmd")).read_text(encoding="utf-8")
    q_lines = json.loads((MATH_FIXTURE_DIR / "questions" / "lines.json").read_text(encoding="utf-8"))
    a_lines = json.loads((MATH_FIXTURE_DIR / "answers" / "lines.json").read_text(encoding="utf-8"))

    res = run_v4_stages_a(
        submission_id="math_regression_unit",
        input_mode="separate",
        question_mmd=q_mmd,
        question_lines=q_lines,
        question_images_dir=MATH_FIXTURE_DIR / "questions" / "mmd" / "images",
        question_page_renders={},
        answer_mmd=a_mmd,
        answer_lines=a_lines,
        answer_images_dir=MATH_FIXTURE_DIR / "answers" / "mmd" / "images",
        answer_page_renders={},
    )

    # 1. Preflight detects Mathematics & ICSE cleanly (zero Physics fallback!)
    assert res.preflight is not None
    assert res.preflight.subject.value == "Mathematics"
    assert res.preflight.board.value == "ICSE"
    assert res.preflight.declared_max_marks.value == 20.0
    assert 5 in res.preflight.characteristics.continuation_header_pages
    assert res.preflight.characteristics.has_ocr_modality_anomalies is True

    # 2. Question structure: 2 sections, 10 parents, 16 assessable units, 5 MCQs, 20 options, 20.0 marks reconciled!
    qinv = res.question_inventory_final
    assert len(qinv.sections) == 2
    assert len(qinv.parent_questions) == 10
    assert len(qinv.assessable_units) == 16
    mcqs = [u for u in qinv.assessable_units if u.question_type == "mcq"]
    assert len(mcqs) == 5
    assert sum(len(u.options) for u in mcqs) == 20
    assert qinv.declared_max_marks == 20.0
    assert qinv.computed_max_marks == 20.0
    assert res.validation_final.marks_reconciliation.reconciled is True
    assert res.validation_final.marks_reconciliation.reconciliation_status == "reconciled"

    # Q3 & Q4 diagram-dependent & Q3 corrupted OCR flagged for visual verification
    by_q = {u.canonical_question_id: u for u in qinv.assessable_units}
    assert (by_q["3"].evidence_characteristics or {}).get("requires_diagram_interpretation") is True
    assert (by_q["3"].evidence_characteristics or {}).get("response_type") == "mathematical_proof"
    assert by_q["3"].requires_visual_verification is True
    assert (by_q["4"].evidence_characteristics or {}).get("requires_diagram_interpretation") is True
    assert "section" not in by_q["5.iii"].question_text_verified.lower()

    # 3. Answer segmentation & mapping: 14/14 answered mapped cleanly, 2/2 unanswered (Q3, Q4), 0 unmapped!
    assert len(res.answer_inventory_final.answers) == 14
    assert res.mapping_final.unmapped_answers == []
    mapped_by_q = {mu.canonical_question_id: mu for mu in res.mapping_final.mapped_units}
    expected_answered = {"1.i", "1.ii", "1.iii", "2.i", "2.ii", "2.iii", "5.i", "5.ii", "5.iii", "6", "7", "8", "9", "10"}
    expected_unanswered = {"3", "4"}
    assert {qid for qid, mu in mapped_by_q.items() if mu.answer_state != "not_answered"} == expected_answered
    assert {qid for qid, mu in mapped_by_q.items() if mu.answer_state == "not_answered"} == expected_unanswered

    # 4. Zero Physics curriculum taxonomy leakage!
    cls = classify_question_inventory(qinv, board_hint="ICSE")
    assert all(c.classification_status == "provisional_unmapped" for c in cls.values())
    assert all("physics" not in c.curriculum_topic_id.lower() for c in cls.values())
    assert all("electromagnetism" not in " ".join(u.topics).lower() for u in qinv.assessable_units)
