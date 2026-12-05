"""Automated unit & adversarial tests for V4.1 transcription fidelity, crops,
span-scoped correction reconciliation, and multidimensional Stage A4 validation.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.analysis.correction_reconciler import (
    build_scoped_answer_crops,
    compute_normalized_box_pct,
    detect_high_res_triggers,
    reconcile_answer_evidence,
)
from app.analysis.schemas_v4 import (
    AnswerBlock,
    AnswerCorrection,
    AnswerInventoryV4,
    BoundingBox,
    MappedQuestionUnit,
    MappingResultV4,
    NormalizedDocument,
    PageDimension,
    QuestionInventoryV4,
    QuestionUnit,
    SourceRegionV4,
    TypedImageAsset,
)
from app.analysis.validator import validate_mapping, validate_multidimensional


def _make_unit(
    qid: str,
    *,
    text: str,
    ocr_text: str = "",
    state: str = "answered",
    corrections: list[AnswerCorrection] | None = None,
    page: int = 2,
    bbox: BoundingBox | None = None,
) -> MappedQuestionUnit:
    reg = SourceRegionV4(
        document_type="answer_script",
        document_id="doc_a",
        page_number=page,
        bounding_box=bbox or BoundingBox(top_left_x=50, top_left_y=100, width=400, height=80),
    )
    return MappedQuestionUnit(
        question_id=f"q_{qid}",
        canonical_question_id=qid,
        original_question_label=qid,
        question_type="short_answer",
        question_text_raw=f"Question {qid}",
        question_text_verified=f"Question {qid}",
        answer_ids=[f"ans_{qid}"],
        answer_state=state,  # type: ignore[arg-type]
        answer_text_raw=ocr_text or text,
        answer_text_normalized=ocr_text or text,
        visual_transcription=text,
        answer_text_final=text,
        corrections=corrections or [],
        answer_page_numbers=[page],
        question_page_numbers=[1],
        answer_source_regions=[reg],
    )


def test_q6b_span_reconciliation_preserves_student_misconception() -> None:
    """Q6(b): correction 'secondary -> Primary' must reconcile at exact span & NEVER rewrite to 'secondary'."""
    unit = _make_unit(
        "6.b",
        text="The secondary coil is thicker than the other coil because it carries more current.",
        corrections=[
            AnswerCorrection(
                original_text="secondary",
                corrected_text="Primary",
                correction_type="margin_replacement",
                page_number=2,
            )
        ],
    )
    triggers = detect_high_res_triggers(unit)
    assert any("secondary" in t and "Primary" in t for t in triggers)

    rec, audit = reconcile_answer_evidence(
        unit,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="clean_no_annotations",
        teacher_isolation_note="",
    )
    # Student's actual intended misconception ("Primary") is preserved!
    assert "Primary" in rec.final_active_response
    assert "secondary" not in rec.final_active_response.lower()
    assert rec.initial_handwritten_text.startswith("The secondary coil")
    assert rec.correction_events[0].reconciliation_status == "reconciled"
    assert rec.correction_events[0].original_text_span is not None
    assert rec.answer_evidence_hash == rec.compute_evidence_hash()
    assert audit["answer_evidence_hash"] == rec.answer_evidence_hash


def test_ambiguous_multiple_occurrences_refuse_global_replacement() -> None:
    """Multiple occurrences of original_text must refuse blind global string replacement."""
    unit = _make_unit(
        "6.b",
        text="The secondary coil has lower turns than the secondary voltage side.",
        corrections=[
            AnswerCorrection(
                original_text="secondary",
                corrected_text="Primary",
                correction_type="crossed_out",
                page_number=2,
            )
        ],
    )
    rec, _ = reconcile_answer_evidence(
        unit,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="clean_no_annotations",
        teacher_isolation_note="",
    )
    assert rec.correction_events[0].reconciliation_status == "ambiguous"
    assert rec.verification_state == "ambiguous"
    assert rec.requires_manual_review is True
    # Did NOT globally replace both occurrences
    assert rec.final_active_response.lower().count("secondary") == 2


def test_student_vs_teacher_correction_authorship() -> None:
    """Teacher corrections must NOT alter student text; ambiguous authorship flags manual review."""
    unit = _make_unit("4", text="The switch S1 is opened.")
    rec_teacher, _ = reconcile_answer_evidence(
        unit,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="overlap_detected_unmasked",
        teacher_isolation_note="Teacher red-ink note present.",
        high_res_override={
            "initial_handwritten_text": "The switch S1 is opened.",
            "final_active_response": "The switch S1 is opened.",
            "answer_state": "answered",
            "correction_events": [
                {
                    "original_text": "opened",
                    "replacement_text": "closed",
                    "correction_type": "overwriting",
                    "author_type": "teacher",
                    "author_confidence": "high",
                }
            ],
            "transcription_confidence": "high",
        },
    )
    assert "opened" in rec_teacher.final_active_response
    assert rec_teacher.correction_events[0].author_type == "teacher"
    assert rec_teacher.verification_state == "verified"

    rec_ambig, _ = reconcile_answer_evidence(
        unit,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="overlap_detected_unmasked",
        teacher_isolation_note="",
        high_res_override={
            "initial_handwritten_text": "The switch S1 is opened.",
            "final_active_response": "The switch S1 is opened.",
            "answer_state": "answered",
            "correction_events": [
                {
                    "original_text": "opened",
                    "replacement_text": "closed",
                    "correction_type": "overwriting",
                    "author_type": "ambiguous",
                    "author_confidence": "low",
                }
            ],
            "transcription_confidence": "low",
        },
    )
    assert rec_ambig.correction_events[0].reconciliation_status == "ambiguous"
    assert rec_ambig.verification_state == "ambiguous"
    assert rec_ambig.requires_manual_review is True


def test_contradictory_q4_transcription_never_silently_accepted() -> None:
    """Q4: 'closed and opened' must flag conflicting_evidence & review rather than picking 'closed'."""
    unit = _make_unit("4", text="The switch S1 is closed and opened as the needle deflects.")
    triggers = detect_high_res_triggers(unit)
    assert any("closed and opened" in t.lower() for t in triggers)

    rec, _ = reconcile_answer_evidence(
        unit,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="clean_no_annotations",
        teacher_isolation_note="",
    )
    assert rec.verification_state == "conflicting_evidence"
    assert rec.requires_manual_review is True
    assert rec.confidence_breakdown.transcription.level == "low"


def test_q5a_crossed_out_fragment_vs_unverified_abrupt_fragment() -> None:
    """Q5(a): High-res confirmed strikethrough -> crossed_out; unverified abrupt fragment -> ambiguous."""
    unit = _make_unit("5.a", text="The principle on")
    triggers = detect_high_res_triggers(unit)
    assert any("abrupt incomplete fragment" in t.lower() for t in triggers)

    # Without high-res confirmation, MUST NOT become 'verified' with high confidence!
    rec_unverified, _ = reconcile_answer_evidence(
        unit,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="clean_no_annotations",
        teacher_isolation_note="",
    )
    assert rec_unverified.verification_state == "ambiguous"
    assert rec_unverified.requires_manual_review is True

    # With high-res confirmation of strikethrough -> cleanly crossed_out!
    rec_crossed, _ = reconcile_answer_evidence(
        unit,
        crop_transforms=[],
        verify_crop_paths=[],
        eval_crop_paths=[],
        teacher_isolation_status="clean_no_annotations",
        teacher_isolation_note="",
        high_res_override={
            "initial_handwritten_text": "The principle on",
            "final_active_response": "",
            "is_entire_attempt_crossed_out": True,
            "answer_state": "crossed_out",
            "crossed_out_content": ["The principle on"],
            "transcription_confidence": "high",
        },
    )
    assert rec_crossed.answer_state == "crossed_out"
    assert rec_crossed.final_active_response == ""
    assert "The principle on" in rec_crossed.crossed_out_content
    assert rec_crossed.verification_state == "verified"
    assert rec_crossed.requires_manual_review is False


def test_coordinate_transforms_and_sibling_clamped_high_res_crops(tmp_path: Path) -> None:
    """Coordinate transforms validate bounds, clamp against sibling answers, and mask far-right margin."""
    # Invalid bbox returns empty (never fabricated)
    bad_pct, bad_px = compute_normalized_box_pct(
        BoundingBox(top_left_x=10, top_left_y=10, width=0, height=50),
        PageDimension(page_number=1, width=1000, height=1500),
    )
    assert bad_pct == [] and bad_px is None

    # Valid bbox scales accurately to percentage
    pct, px = compute_normalized_box_pct(
        BoundingBox(top_left_x=100, top_left_y=300, width=500, height=150),
        PageDimension(page_number=1, width=1000, height=1500),
        image_size=(2000, 3000),
    )
    assert pct == [10.0, 20.0, 50.0, 10.0]
    assert px == [200, 600, 1200, 900]

    # Create synthetic page render with Q7(a) above and Q7(b) below + far-right teacher mark
    page_path = tmp_path / "source_page_3.jpg"
    Image.new("RGB", (1000, 1400), color=(255, 255, 255)).save(page_path)

    u_7a = _make_unit(
        "7.a",
        text="Faraday's laws state that...",
        page=3,
        bbox=BoundingBox(top_left_x=60, top_left_y=200, width=600, height=120),
    )
    u_7b = _make_unit(
        "7.b",
        text="Lenz's law opposes the change...",
        page=3,
        bbox=BoundingBox(top_left_x=60, top_left_y=400, width=600, height=140),
    )
    answer_doc = NormalizedDocument(
        document_id="doc_a",
        document_type="answer_script",
        page_count=3,
        page_dimensions=[PageDimension(page_number=3, width=1000, height=1400)],
        image_assets=[
            TypedImageAsset(
                asset_id="ta_1",
                document_type="answer_script",
                document_id="doc_a",
                page_number=3,
                asset_role="teacher_annotation",
                source_reference="ta.jpg",
                bounding_box=BoundingBox(top_left_x=840, top_left_y=220, width=90, height=60),
            )
        ],
    )

    transforms, verify_paths, eval_paths, iso_status, _ = build_scoped_answer_crops(
        u_7a,
        all_units=[u_7a, u_7b],
        answer_doc=answer_doc,
        answer_page_renders={3: page_path},
        crops_dir=tmp_path / "crops",
    )
    assert len(transforms) == 1
    assert len(verify_paths) == 1 and verify_paths[0].is_file()
    assert len(eval_paths) == 1 and eval_paths[0].is_file()
    # Clamped bottom must be strictly above Q7(b)'s top (400)!
    assert transforms[0].crop_box_pixels[3] <= 365
    # Right margin masked cleanly on eval crop
    assert iso_status == "right_margin_masked"
    assert transforms[0].teacher_margin_masked is True


def test_multidimensional_validation_question_level_gating() -> None:
    """Ambiguity in one question gates ONLY that unit while unaffected units remain ready."""
    q1 = QuestionUnit(
        question_id="q_1",
        original_question_label="1",
        canonical_question_id="1",
        question_type="short_answer",
        question_text_raw="Define soft iron core.",
        question_text_verified="Define soft iron core.",
        max_marks=2.0,
        marks_allocation_status="explicit",
        page_numbers=[1],
    )
    q2 = QuestionUnit(
        question_id="q_2",
        original_question_label="2",
        canonical_question_id="2",
        question_type="short_answer",
        question_text_raw="State switch status.",
        question_text_verified="State switch status.",
        max_marks=2.0,
        marks_allocation_status="explicit",
        page_numbers=[1],
    )
    q_inv = QuestionInventoryV4(
        document_id="doc_q",
        declared_max_marks=4.0,
        computed_max_marks=4.0,
        parent_questions=[q1, q2],
        assessable_units=[q1, q2],
    ).seal()

    a_inv = AnswerInventoryV4(
        document_id="doc_a",
        answers=[
            AnswerBlock(answer_id="ans_1", normalized_question_label="1", answer_text_raw="Soft iron loses magnetism easily.", answer_text_final="Soft iron loses magnetism easily.", answer_page_numbers=[1]),
            AnswerBlock(answer_id="ans_2", normalized_question_label="2", answer_text_raw="Switch is closed and opened.", answer_text_final="Switch is closed and opened.", answer_page_numbers=[1]),
        ],
    )
    mu1 = _make_unit("1", text="Soft iron loses magnetism easily.", page=1)
    mu1.question_text_raw = q1.question_text_raw
    mu1.max_marks = 2.0
    mu1.answer_ids = ["ans_1"]
    mu2 = _make_unit("2", text="Switch is closed and opened.", page=1)
    mu2.question_text_raw = q2.question_text_raw
    mu2.max_marks = 2.0
    mu2.answer_ids = ["ans_2"]
    mapping = MappingResultV4(
        question_inventory_hash=q_inv.immutable_hash,
        mapped_units=[mu1, mu2],
    )

    struct_val = validate_mapping(q_inv, a_inv, mapping)
    ev1, _ = reconcile_answer_evidence(
        mu1, crop_transforms=[], verify_crop_paths=[], eval_crop_paths=[],
        teacher_isolation_status="clean_no_annotations", teacher_isolation_note="",
    )
    ev2, _ = reconcile_answer_evidence(
        mu2, crop_transforms=[], verify_crop_paths=[], eval_crop_paths=[],
        teacher_isolation_status="clean_no_annotations", teacher_isolation_note="",
    )

    md = validate_multidimensional(q_inv, a_inv, mapping, struct_val, {"1": ev1, "2": ev2})
    assert md.structural_validation == "passed"
    assert md.transcription_validation == "review_required"
    assert md.evaluation_readiness == "partially_ready"
    assert md.evaluation_allowed is True
    assert md.is_provisional is True
    assert md.question_outcomes["1"].readiness == "ready"
    assert md.question_outcomes["2"].readiness == "blocked_review_required"
    assert "2" in md.affected_question_ids
