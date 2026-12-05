"""Replay-based and visually-mocked regression tests on the supplied Physics examination.

Preserves the original backend/output/Physics_test_68ddff8a/ fixture read-only.
Clearly distinguishes:
- Offline OCR-replay deterministic test (no external calls)
- Visual-recovery-mocked replay test (simulates multimodal Bedrock verification)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.analysis.metrics import score_against_ground_truth
from app.analysis.pipeline_v4 import run_v4_stages_a
from app.analysis.visual_verifier import VisualVerifier

BACKEND_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = BACKEND_ROOT / "output" / "Physics_test_68ddff8a"
GT_PATH = BACKEND_ROOT / "tests" / "fixtures" / "physics_exam_ground_truth.json"


def _load_fixture_inputs():
    q_mmd = (FIXTURE_DIR / "questions" / "mmd" / "397f336c-18c9-4eaf-a546-c94dba9a7691.mmd").read_text(encoding="utf-8")
    q_lines = json.loads((FIXTURE_DIR / "questions" / "lines.json").read_text(encoding="utf-8"))
    a_mmd = (FIXTURE_DIR / "answers" / "mmd" / "9e4832a0-4e2e-4d97-b14b-e6c90981b5f5.mmd").read_text(encoding="utf-8")
    a_lines = json.loads((FIXTURE_DIR / "answers" / "lines.json").read_text(encoding="utf-8"))
    baseline = json.loads((FIXTURE_DIR / "mapping.json").read_text(encoding="utf-8"))
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    return q_mmd, q_lines, a_mmd, a_lines, baseline, gt


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Supplied regression fixture not present locally.")
def test_replay_deterministic_stage_a_structural_recall() -> None:
    """Offline OCR-replay test: confirms 8/8 parents, 14/14 units, 20 marks, 0 lost answers."""
    q_mmd, q_lines, a_mmd, a_lines, baseline, gt = _load_fixture_inputs()

    res = run_v4_stages_a(
        submission_id="regression_replay_offline",
        input_mode="separate",
        question_mmd=q_mmd,
        question_lines=q_lines,
        question_images_dir=FIXTURE_DIR / "questions" / "mmd" / "images",
        question_page_renders={},
        answer_mmd=a_mmd,
        answer_lines=a_lines,
        answer_images_dir=FIXTURE_DIR / "answers" / "mmd" / "images",
        answer_page_renders={},
        verifier=None,
    )

    q_inv = res.question_inventory_final
    assert len(q_inv.parent_questions) == 8
    assert len(q_inv.assessable_units) == 14
    assert q_inv.declared_max_marks == 20.0
    assert q_inv.computed_max_marks == 20.0
    assert res.validation_final.evaluation_allowed is True
    assert res.validation_final.coverage_metrics["lost_answer_count"] == 0
    assert res.validation_final.coverage_metrics["unmapped_answer_count"] == 0

    by_id = {u.canonical_question_id: u for u in res.mapping_final.mapped_units}
    # Verify Q2 is calorimetry (NOT Q4 compass!), Q3 & Q4 present under true IDs
    assert "ice" in by_id["2"].question_text_verified.lower()
    assert "soft iron" in by_id["3"].question_text_verified.lower()
    assert "magnetic compass" in by_id["4"].question_text_verified.lower()
    # Verify subquestions 5.a/b, 6.a/b, 7.a/b independent & shared_parent marks preserved
    for sid in ("5.a", "5.b", "6.a", "6.b", "7.a", "7.b"):
        assert sid in by_id
        assert by_id[sid].max_marks is None
        assert by_id[sid].marks_allocation_status == "shared_parent"
    # Verify all 10 substantive attempts are mapped (not marked unanswered)
    for sid in ("1.i", "1.ii", "1.iii", "1.iv", "3", "4", "6.a", "6.b", "7.a", "7.b"):
        assert by_id[sid].answer_state != "not_answered"
        assert by_id[sid].answer_ids
    # Verify 2, 5.b, 8 are unanswered
    for sid in ("2", "5.b", "8"):
        assert by_id[sid].answer_state == "not_answered"
    # Verify Q1(i) missing option B and Q1(iii) truncated option D were automatically flagged
    q_by_id = {u.canonical_question_id: u for u in q_inv.assessable_units}
    assert q_by_id["1.i"].requires_visual_verification is True
    assert q_by_id["1.ii"].requires_visual_verification is True
    assert q_by_id["1.iii"].requires_visual_verification is True

    # Score against ground truth (note: 5.a crossed-out visual state needs visual verifier)
    scored = score_against_ground_truth(
        ground_truth=gt,
        baseline_mapping=baseline,
        questions=q_inv,
        mapping=res.mapping_final,
        validation=res.validation_final,
    )
    assert scored["summary_metrics"]["parent_question_recall"] == "8/8"
    assert scored["summary_metrics"]["assessable_question_recall"] == "14/14"
    assert scored["summary_metrics"]["explicit_subquestion_coverage"] == "10/10"
    assert scored["summary_metrics"]["substantive_attempted_answer_coverage"] == "10/10"
    assert scored["summary_metrics"]["correct_substantive_answer_associations"] == "10/10"
    assert scored["summary_metrics"]["lost_substantive_answer_blocks"] == 0
    assert scored["summary_metrics"]["substantive_answers_marked_unanswered"] == 0


@pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="Supplied regression fixture not present locally.")
def test_replay_with_mocked_visual_recovery_achieves_full_acceptance(tmp_path: Path) -> None:
    """Visual-recovery-mocked replay test verifying MCQ restoration, Q4 conclusion, and Q5.a crossed-out."""
    q_mmd, q_lines, a_mmd, a_lines, baseline, gt = _load_fixture_inputs()

    # Create dummy local page renders so visual verifier attaches valid files
    q_pg1 = tmp_path / "q1.jpg"
    a_pg1 = tmp_path / "a1.jpg"
    a_pg2 = tmp_path / "a2.jpg"
    a_pg3 = tmp_path / "a3.jpg"
    from PIL import Image
    for p in (q_pg1, a_pg1, a_pg2, a_pg3):
        Image.new("RGB", (200, 200), color=(255, 255, 255)).save(p)

    def _mock_vision(_prompt: str, _images: list, _max_tokens: int, stage: str) -> dict:
        if stage == "visual_verify_q_p1":
            return {
                "text": json.dumps({
                    "page_number": 1,
                    "verified_items": [
                        {
                            "canonical_question_id": "1.i",
                            "verified_label": "i",
                            "question_text_verified": "The resultant magnetic field at point P situated midway between two parallel wires (placed horizontally) each carrying a steady current I is",
                            "options": [
                                {"label": "a", "text_verified": "in the same direction as the current in the wires", "is_graphical": False},
                                {"label": "b", "text_verified": "in the vertically upward direction", "is_graphical": False},
                                {"label": "c", "text_verified": "zero", "is_graphical": False},
                                {"label": "d", "text_verified": "in the vertically downward direction", "is_graphical": False},
                            ],
                            "max_marks": 1,
                            "uncertainty_reasons": [],
                        },
                        {
                            "canonical_question_id": "1.ii",
                            "verified_label": "ii",
                            "question_text_verified": "The pattern of the magnetic field produced inside a current - carrying solenoid is",
                            "options": [
                                {"label": "a", "text_verified": "[parallel straight field lines]", "is_graphical": True},
                                {"label": "b", "text_verified": "[concentric circles]", "is_graphical": True},
                                {"label": "c", "text_verified": "[oval loops]", "is_graphical": True},
                                {"label": "d", "text_verified": "[diverging curves]", "is_graphical": True},
                            ],
                            "max_marks": 1,
                            "uncertainty_reasons": [],
                        },
                        {
                            "canonical_question_id": "1.iii",
                            "verified_label": "iii",
                            "question_text_verified": "Which of the following has its working based on electromagnetic induction?",
                            "options": [
                                {"label": "a", "text_verified": "DC motor", "is_graphical": False},
                                {"label": "b", "text_verified": "AC generator", "is_graphical": False},
                                {"label": "c", "text_verified": "Transformer", "is_graphical": False},
                                {"label": "d", "text_verified": "both 'b' and 'c'.", "is_graphical": False},
                            ],
                            "max_marks": 1,
                            "uncertainty_reasons": [],
                        },
                    ],
                }),
                "stopReason": "end_turn",
                "usage": {"inputTokens": 400, "outputTokens": 250, "totalTokens": 650},
            }
        if stage == "visual_verify_a_p1":
            return {
                "text": json.dumps({
                    "page_number": 1,
                    "teacher_total_marks_reference": {"awarded": 6, "max_marks": 20},
                    "verified_blocks": [
                        {"answer_id": "ans_001", "detected_question_label": "1) i)", "normalized_question_label": "1.i", "visual_transcription": "d) in the vertically downward direction", "answer_state": "answered", "crossed_out_content": ["c) zero"]},
                        {"answer_id": "ans_002", "detected_question_label": "ii)", "normalized_question_label": "1.ii", "visual_transcription": "(a) [Student drew parallel horizontal lines with rightward arrows]", "answer_state": "answered"},
                        {"answer_id": "ans_003", "detected_question_label": "iii)", "normalized_question_label": "1.iii", "visual_transcription": "(d) both 'b' and 'c'", "answer_state": "answered"},
                        {"answer_id": "ans_004", "detected_question_label": "iv)", "normalized_question_label": "1.iv", "visual_transcription": "(a) 11.25 KJ", "answer_state": "answered"},
                        {"answer_id": "ans_005", "detected_question_label": "Q3)", "normalized_question_label": "3", "visual_transcription": "Soft iron is generally used instead of steel as the core of electromagnet as soft iron will act as a temporary magnet and its magnetic field can be changed for different purpose but steel will act as a permanent magnet and its magnetic field can't be changed, therefore soft iron is used as the core of electromagnet.", "answer_state": "answered"},
                    ],
                }),
                "stopReason": "end_turn",
                "usage": {"inputTokens": 500, "outputTokens": 300, "totalTokens": 800},
            }
        if stage == "visual_verify_a_p2":
            return {
                "text": json.dumps({
                    "page_number": 2,
                    "verified_blocks": [
                        {"answer_id": "ans_006", "detected_question_label": "Q4)", "normalized_question_label": "4", "visual_transcription": "The switch S1 is opened as the direction of magnetic compass is toward south pole and if there is any magnetic field created then there would be a deflection in the magnetic compass.", "answer_state": "answered"},
                        {"answer_id": "ans_007", "detected_question_label": "Q5)", "normalized_question_label": "5", "visual_transcription": "", "answer_state": "crossed_out", "crossed_out_content": ["Q5) The principle on"]},
                        {"answer_id": "ans_008", "detected_question_label": "(a)", "normalized_question_label": "6.a", "visual_transcription": "It is a step down transformer as it have highest amount of wires in primary coil and least amount of wires in secondary coil.", "answer_state": "answered"},
                        {"answer_id": "ans_009", "detected_question_label": "(b)", "normalized_question_label": "6.b", "visual_transcription": "In this type of transformer the wires of primary coil is thicker, as it is intaking the huge amount of electricity, and then making it into lower volts.", "answer_state": "answered", "corrections": [{"original_text": "secondary", "corrected_text": "Primary", "correction_type": "margin_replacement"}]},
                    ],
                }),
                "stopReason": "end_turn",
                "usage": {"inputTokens": 500, "outputTokens": 300, "totalTokens": 800},
            }
        return {
            "text": json.dumps({
                "page_number": 3,
                "verified_blocks": [
                    {"answer_id": "ans_010", "detected_question_label": "a)", "normalized_question_label": "7.a", "visual_transcription": "Faraday's laws state that the induced current travels at the direction of the electromagnet.", "answer_state": "answered", "crossed_out_content": ["a) Farady's laws"]},
                    {"answer_id": "ans_011", "detected_question_label": "b)", "normalized_question_label": "7.b", "visual_transcription": "Lenz's law state that the direction of induced current works against the cause which it produces. Lenz's explains energy conservation as when the magnet is kept closer to the solenoid then there is same poles but if we take it more closer then there will be different poles, so this process doesn't have an end and thus it gives us the explaination of energy conservation.", "answer_state": "answered"},
                ],
            }),
            "stopReason": "end_turn",
            "usage": {"inputTokens": 500, "outputTokens": 300, "totalTokens": 800},
        }

    verifier = VisualVerifier(invoke_fn=_mock_vision)
    res = run_v4_stages_a(
        submission_id="regression_replay_visual_mock",
        input_mode="separate",
        question_mmd=q_mmd,
        question_lines=q_lines,
        question_images_dir=FIXTURE_DIR / "questions" / "mmd" / "images",
        question_page_renders={1: q_pg1},
        answer_mmd=a_mmd,
        answer_lines=a_lines,
        answer_images_dir=FIXTURE_DIR / "answers" / "mmd" / "images",
        answer_page_renders={1: a_pg1, 2: a_pg2, 3: a_pg3},
        verifier=verifier,
    )

    by_id = {u.canonical_question_id: u for u in res.mapping_final.mapped_units}
    # Q1(i) option B restored!
    assert [o.label for o in by_id["1.i"].options] == ["a", "b", "c", "d"]
    assert "vertically upward" in by_id["1.i"].options[1].text_verified.lower()
    # Q1(ii) all 4 graphical options preserved!
    assert len(by_id["1.ii"].options) == 4
    assert all(o.image_assets for o in by_id["1.ii"].options)
    # Q1(iii) option D restored!
    assert "and 'c'" in by_id["1.iii"].options[3].text_verified.lower()
    # Q4 conclusion 'opened' restored!
    assert "opened" in by_id["4"].visual_transcription.lower()
    # Q5.a crossed-out vs Q5.b not_answered!
    assert by_id["5.a"].answer_state == "crossed_out"
    assert by_id["5.b"].answer_state == "not_answered"
    # Validation clean pass!
    assert res.validation_final.validation_status == "passed"
    assert res.validation_final.evaluation_allowed is True

    scored = score_against_ground_truth(
        ground_truth=gt,
        baseline_mapping=baseline,
        questions=res.question_inventory_final,
        mapping=res.mapping_final,
        validation=res.validation_final,
    )
    assert scored["summary_metrics"]["answer_state_classification_accuracy"] == 1.0
    assert scored["summary_metrics"]["verified_examination_max_marks"] == 20.0
    assert all(row["remaining_issue"] is None for row in scored["per_question_comparison"])


def test_v4_1_full_pipeline_replay_acceptance(tmp_path: Path) -> None:
    """End-to-end V4.1 replay on real Physics fixture verifies all Section 32 acceptance criteria."""
    from app.analysis.pipeline_v4_1 import run_v4_1_pipeline

    q_mmd = (FIXTURE_DIR / "questions" / "mmd" / "397f336c-18c9-4eaf-a546-c94dba9a7691.mmd").read_text(encoding="utf-8")
    a_mmd = (FIXTURE_DIR / "answers" / "mmd" / "9e4832a0-4e2e-4d97-b14b-e6c90981b5f5.mmd").read_text(encoding="utf-8")
    q_lines = json.loads((FIXTURE_DIR / "questions" / "lines.json").read_text(encoding="utf-8"))
    a_lines = json.loads((FIXTURE_DIR / "answers" / "lines.json").read_text(encoding="utf-8"))

    # Use real rendered answer pages from the read-only fixture (never modifying them!)
    a_renders = {
        i: FIXTURE_DIR / "answers" / "page_renders" / f"source_page_{i}.jpg"
        for i in (1, 2, 3)
        if (FIXTURE_DIR / "answers" / "page_renders" / f"source_page_{i}.jpg").is_file()
    }
    q_pg1 = tmp_path / "q1.jpg"
    q_pg1.write_bytes(b"\xff\xd8\xff\xd9")

    def _mock_vision(prompt: str, images: list, max_tokens: int, stage: str) -> dict:
        if stage == "visual_verify_q_p1":
            return {
                "text": json.dumps({
                    "page_number": 1,
                    "verified_items": [
                        {
                            "canonical_question_id": "1.i",
                            "verified_label": "i",
                            "question_text_verified": "Two parallel wires carry equal current in the same direction. The magnetic field at the midpoint between them is:",
                            "options": [
                                {"label": "a", "text_verified": "in the direction of current", "is_graphical": False},
                                {"label": "b", "text_verified": "vertically upward", "is_graphical": False},
                                {"label": "c", "text_verified": "zero", "is_graphical": False},
                                {"label": "d", "text_verified": "in the vertically downward direction", "is_graphical": False},
                            ],
                            "max_marks": 1,
                        },
                        {
                            "canonical_question_id": "1.ii",
                            "verified_label": "ii",
                            "question_text_verified": "Which diagram represents a uniform magnetic field?",
                            "options": [
                                {"label": "a", "text_verified": "[parallel straight lines]", "is_graphical": True},
                                {"label": "b", "text_verified": "[concentric circles]", "is_graphical": True},
                                {"label": "c", "text_verified": "[oval loops]", "is_graphical": True},
                                {"label": "d", "text_verified": "[diverging curves]", "is_graphical": True},
                            ],
                            "max_marks": 1,
                        },
                        {
                            "canonical_question_id": "1.iii",
                            "verified_label": "iii",
                            "question_text_verified": "Which of the following has its working based on electromagnetic induction?",
                            "options": [
                                {"label": "a", "text_verified": "DC motor", "is_graphical": False},
                                {"label": "b", "text_verified": "AC generator", "is_graphical": False},
                                {"label": "c", "text_verified": "Transformer", "is_graphical": False},
                                {"label": "d", "text_verified": "both 'b' and 'c'.", "is_graphical": False},
                            ],
                            "max_marks": 1,
                        },
                    ],
                }),
                "usage": {"inputTokens": 300, "outputTokens": 200, "totalTokens": 500},
            }
        if stage == "visual_verify_a_p1":
            return {
                "text": json.dumps({
                    "page_number": 1,
                    "teacher_total_marks_reference": {"awarded": 6, "max_marks": 20},
                    "verified_blocks": [
                        {"answer_id": "ans_001", "detected_question_label": "1) i)", "normalized_question_label": "1.i", "visual_transcription": "d) in the vertically downward direction", "answer_state": "answered"},
                        {"answer_id": "ans_002", "detected_question_label": "ii)", "normalized_question_label": "1.ii", "visual_transcription": "(a) [Student drew parallel horizontal lines with rightward arrows]", "answer_state": "answered"},
                        {"answer_id": "ans_003", "detected_question_label": "iii)", "normalized_question_label": "1.iii", "visual_transcription": "(d) both 'b' and 'c'", "answer_state": "answered"},
                        {"answer_id": "ans_004", "detected_question_label": "iv)", "normalized_question_label": "1.iv", "visual_transcription": "(a) 11.25 kJ", "answer_state": "answered"},
                        {"answer_id": "ans_005", "detected_question_label": "Q3)", "normalized_question_label": "3", "visual_transcription": "Soft iron acts as a temporary magnet and loses its magnetism when current is switched off, whereas steel acts as a permanent magnet.", "answer_state": "answered"},
                    ],
                }),
                "usage": {"inputTokens": 400, "outputTokens": 220, "totalTokens": 620},
            }
        if stage == "visual_verify_a_p2":
            return {
                "text": json.dumps({
                    "page_number": 2,
                    "verified_blocks": [
                        {"answer_id": "ans_006", "detected_question_label": "Q4)", "normalized_question_label": "4", "visual_transcription": "The switch S1 is opened as the compass points toward south pole.", "answer_state": "answered"},
                        {"answer_id": "ans_007", "detected_question_label": "Q5)", "normalized_question_label": "5", "visual_transcription": "The principle on", "answer_state": "answered"},
                        {"answer_id": "ans_008", "detected_question_label": "(a)", "normalized_question_label": "6.a", "visual_transcription": "It is a step down transformer as primary has more turns than secondary.", "answer_state": "answered"},
                        {"answer_id": "ans_009", "detected_question_label": "(b)", "normalized_question_label": "6.b", "visual_transcription": "The secondary coil is thicker because it intakes huge electricity.", "answer_state": "answered", "corrections": [{"original_text": "secondary", "corrected_text": "Primary", "correction_type": "margin_replacement"}]},
                    ],
                }),
                "usage": {"inputTokens": 400, "outputTokens": 220, "totalTokens": 620},
            }
        if stage == "visual_verify_a_p3":
            return {
                "text": json.dumps({
                    "page_number": 3,
                    "verified_blocks": [
                        {"answer_id": "ans_010", "detected_question_label": "a)", "normalized_question_label": "7.a", "visual_transcription": "Faraday's laws state that the induced current travels at the direction of the electromagnet.", "answer_state": "answered"},
                        {"answer_id": "ans_011", "detected_question_label": "b)", "normalized_question_label": "7.b", "visual_transcription": "Lenz's law opposes the cause which produces it.", "answer_state": "answered"},
                    ],
                }),
                "usage": {"inputTokens": 400, "outputTokens": 220, "totalTokens": 620},
            }
        # High-res header marks box audit (V4.1.1)
        if stage == "verify_header_marks_box":
            return {
                "text": json.dumps({
                    "printed_max_marks": 20,
                    "examiner_obtained_marks": 6,
                    "raw_marks_text": "6/20",
                    "verified": True,
                    "evidence_description": "Handwritten examiner score 6/20 observed in header box.",
                }),
                "usage": {"inputTokens": 150, "outputTokens": 60, "totalTokens": 210},
            }
        # Graphical MCQ extraction (V4.1.1)
        if stage == "graphical_mcq_extract_q1.ii":
            return {
                "text": json.dumps({
                    "selected_option_id": "a",
                    "has_written_label": True,
                    "has_drawn_option": True,
                    "has_tick_or_circle": False,
                    "has_crossed_out_option": False,
                    "candidate_options": ["a"],
                    "evidence_summary": "Written (a) plus drawn parallel field lines.",
                    "uncertainty_reason": "",
                }),
                "usage": {"inputTokens": 150, "outputTokens": 60, "totalTokens": 210},
            }
        if stage == "high_res_verify_q4":
            return {
                "text": json.dumps({
                    "question_id": "4",
                    "answer_id": "ans_006",
                    "initial_handwritten_text": "The switch S1 is opened as the compass points toward south pole.",
                    "final_active_response": "The switch S1 is opened as the compass points toward south pole.",
                    "is_entire_attempt_crossed_out": False,
                    "answer_state": "answered",
                    "transcription_confidence": "high",
                }),
                "usage": {"inputTokens": 200, "outputTokens": 80, "totalTokens": 280},
            }
        # High-res targeted verification for Q5(a) & Q6(b)
        if stage == "high_res_verify_q5.a":
            return {
                "text": json.dumps({
                    "question_id": "5.a",
                    "answer_id": "ans_007",
                    "initial_handwritten_text": "The principle on",
                    "final_active_response": "",
                    "is_entire_attempt_crossed_out": True,
                    "answer_state": "crossed_out",
                    "crossed_out_content": ["The principle on"],
                    "transcription_confidence": "high",
                }),
                "usage": {"inputTokens": 200, "outputTokens": 80, "totalTokens": 280},
            }
        return {
            "text": json.dumps({
                "question_id": "6.b",
                "answer_id": "ans_009",
                "initial_handwritten_text": "The secondary coil is thicker because it intakes huge electricity.",
                "final_active_response": "The Primary coil is thicker because it intakes huge electricity.",
                "is_entire_attempt_crossed_out": False,
                "answer_state": "answered",
                "correction_events": [
                    {
                        "original_text": "secondary",
                        "replacement_text": "Primary",
                        "correction_type": "margin_replacement",
                        "author_type": "student",
                        "author_confidence": "high",
                    }
                ],
                "transcription_confidence": "high",
            }),
            "usage": {"inputTokens": 200, "outputTokens": 100, "totalTokens": 300},
        }

    def _mock_b0(prompt: str, images: list, max_tokens: int, stage: str) -> dict:
        sols = [
            {"question_id": "1.i", "expected_answer": "Option (c) zero.", "correct_option_id": "c", "rubric_requirements": [{"requirement_id": "req_1.i_1", "description": "Select option (c) zero."}]},
            {"question_id": "1.ii", "expected_answer": "Option (a) parallel equidistant lines.", "correct_option_id": "a", "rubric_requirements": [{"requirement_id": "req_1.ii_1", "description": "Select option (a)."}]},
            {"question_id": "1.iii", "expected_answer": "Option (d) both 'b' and 'c'.", "correct_option_id": "d", "rubric_requirements": [{"requirement_id": "req_1.iii_1", "description": "Select option (d)."}]},
            {"question_id": "1.iv", "expected_answer": "Option (a) 11.25 kJ.", "correct_option_id": "a", "rubric_requirements": [{"requirement_id": "req_1.iv_1", "description": "Select option (a) 11.25 kJ."}]},
            {"question_id": "2", "expected_answer": "Calorimetry calculation", "rubric_requirements": [{"requirement_id": "req_2_1", "description": "Apply heat lost = heat gained."}]},
            {"question_id": "3", "expected_answer": "Soft iron has low retentivity and acts as a temporary magnet.", "rubric_requirements": [{"requirement_id": "req_3_1", "description": "Explain why soft iron is used as an electromagnet core."}]},
            {"question_id": "4", "expected_answer": "Switch S1 is closed because current creates a magnetic field that deflects the compass.", "rubric_requirements": [{"requirement_id": "req_4_1", "description": "State switch S1 is closed with magnetic field reasoning."}]},
            {"question_id": "5.a", "expected_answer": "Force on a current-carrying coil in a magnetic field.", "rubric_requirements": [{"requirement_id": "req_5.a_1", "description": "State DC motor working principle."}]},
            {"question_id": "5.b", "expected_answer": "Increase current, number of turns, or magnetic field.", "rubric_requirements": [{"requirement_id": "req_5.b_1", "description": "State two ways to increase motor speed."}]},
            {"question_id": "6.a", "expected_answer": "Step-down transformer because primary has more turns than secondary.", "rubric_requirements": [{"requirement_id": "req_6.a_1", "description": "Identify step-down transformer with turns reason."}]},
            {"question_id": "6.b", "expected_answer": "Secondary coil is thicker because it carries higher current at lower voltage.", "rubric_requirements": [{"requirement_id": "req_6.b_1", "description": "Identify secondary coil as thicker with higher current reason."}]},
            {"question_id": "7.a", "expected_answer": "Changing magnetic flux induces EMF proportional to rate of change of flux.", "rubric_requirements": [{"requirement_id": "req_7.a_1", "description": "State Faraday's two laws of electromagnetic induction."}]},
            {"question_id": "7.b", "expected_answer": "Mechanical work done against opposing force converts to electrical energy.", "rubric_requirements": [{"requirement_id": "req_7.b_1", "description": "Explain how Lenz's law obeys conservation of energy."}]},
            {"question_id": "8", "expected_answer": "Method of mixtures calculation", "rubric_requirements": [{"requirement_id": "req_8_1", "description": "Apply calorimetry equation."}]},
        ]
        return {"text": json.dumps({"reference_solutions": sols}), "usage": {"inputTokens": 400, "outputTokens": 400, "totalTokens": 800}}

    def _mock_b(prompt: str, images: list, max_tokens: int, stage: str) -> dict:
        qid = stage.replace("stage_b_eval_q", "")
        if qid in {"3", "6.a"}:
            return {
                "text": json.dumps({
                    "question_id": qid,
                    "dimensions": {"response_correctness": "strong", "conceptual_correctness": "strong", "evidence_sufficiency": "moderate"},
                    "requirement_assessments": [{"requirement_id": f"req_{qid}_1", "assessment": "met", "explanation": "Requirement satisfied accurately."}],
                    "claims": [{"claim_type": "demonstrated_concept", "statement": f"Correct explanation for Q{qid}."}],
                    "concise_verdict": "Correct conceptual explanation.",
                    "why_explanation": "Student accurately satisfied the core rubric requirement.",
                    "what_to_improve": "",
                }),
                "usage": {"inputTokens": 250, "outputTokens": 120, "totalTokens": 370},
            }
        return {
            "text": json.dumps({
                "question_id": qid,
                "dimensions": {"response_correctness": "incorrect", "conceptual_correctness": "incorrect", "evidence_sufficiency": "moderate"},
                "requirement_assessments": [{"requirement_id": f"req_{qid}_1", "assessment": "not_met", "explanation": "Core scientific relationship is incorrect or incomplete."}],
                "claims": [{"claim_type": "misconception", "statement": f"Conceptual misconception demonstrated on Q{qid}."}],
                "concise_verdict": f"Incorrect response for Q{qid}.",
                "why_explanation": f"Response does not match the scientific principle for Q{qid}.",
                "what_to_improve": f"Revise Q{qid} core concept.",
            }),
            "usage": {"inputTokens": 250, "outputTokens": 120, "totalTokens": 370},
        }

    res = run_v4_1_pipeline(
        submission_id="physics_v41_replay",
        input_mode="separate",
        question_mmd=q_mmd,
        question_lines=q_lines,
        question_images_dir=FIXTURE_DIR / "questions" / "mmd" / "images",
        question_page_renders={1: q_pg1},
        answer_mmd=a_mmd,
        answer_lines=a_lines,
        answer_images_dir=FIXTURE_DIR / "answers" / "mmd" / "images",
        answer_page_renders=a_renders,
        work_dir=tmp_path / "work",
        verifier=VisualVerifier(invoke_fn=_mock_vision),
        b0_invoke_fn=_mock_b0,
        b_invoke_fn=_mock_b,
        cache_dir=tmp_path / "cache",
        use_reference_cache=False,
    )

    fe = res.frontend_response
    by_q = {q.question_id: q for q in fe.questions}
    # 1. All 14 assessable units preserved & reconciled
    assert fe.counts.total_assessable_units == 14
    assert fe.counts.parent_question_count == 8
    assert (
        fe.counts.correct
        + fe.counts.partial
        + fe.counts.incorrect
        + fe.counts.unanswered
        + fe.counts.crossed_out
        + fe.counts.requires_review
    ) == 14
    # 2. Q1(i) wrong MCQ -> incorrect; Q1(iv) right MCQ -> correct with limited evidence
    assert by_q["1.i"].outcome_category == "incorrect"
    assert by_q["1.iv"].outcome_category == "correct"
    assert by_q["1.iv"].dimensions.calculation_correctness == "not_applicable"
    # 3. Q3 & Q6(a) met requirements -> 'correct' (never downgraded on grammar!)
    assert by_q["3"].outcome_category == "correct"
    assert by_q["6.a"].outcome_category == "correct"
    # 4. Q5(a) crossed_out, Q5(b)/Q2/Q8 unanswered -> ZERO confirmed misconceptions!
    assert by_q["5.a"].outcome_category == "crossed_out"
    assert by_q["5.b"].outcome_category == "unanswered"
    assert by_q["2"].outcome_category == "unanswered"
    assert by_q["8"].outcome_category == "unanswered"
    # 5. Q6(b) preserves student's 'Primary' misconception (never rewritten to 'secondary'!)
    assert "Primary" in by_q["6.b"].student_final_response
    assert by_q["6.b"].outcome_category == "incorrect"
    # 6. Q7(a) has ZERO Lenz's law contamination!
    assert "lenz" not in by_q["7.a"].student_final_response.lower()
    # 7. Q4 classified strictly under Electromagnetism (never Calorimetry!)
    assert by_q["4"].chapter == "Electromagnetism"
    # 8. Q3 opens Answer Page 1!
    assert by_q["3"].answer_page_numbers == [1]
    # 9. Official teacher score 6/20 separated cleanly
    assert fe.official_score is not None and fe.official_score["awarded"] == 6.0
    # 10. B1 & C1 validation both passed!
    assert res.evaluation_validation.validation_status in {"passed", "passed_after_repair"}
    assert res.learning_profile_validation.validation_status in {"passed", "passed_after_repair", "provisional"}

    # 11. Compat report + analysis_to_markdown serialize cleanly (live submission path!)
    from app.analysis.pipeline_v4_1 import build_compat_analysis_report_v4_1
    from app.analysis.runner import analysis_to_markdown

    compat = build_compat_analysis_report_v4_1(
        res,
        model_ids_used=["mock"],
        image_files=[],
        out_dir_name="physics_v41_replay",
        model_key="nova-pro",
        routing="apac",
        estimated_cost_usd=0.05,
    )
    md_text = analysis_to_markdown(compat)
    assert "## Demonstrated strengths" in md_text
    assert "## Mistakes and misconceptions" in md_text
    assert compat["v4_1"]["counts"]["total_assessable_units"] == 14
