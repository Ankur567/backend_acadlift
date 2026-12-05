"""Stage C (Structured Learning Intelligence) & Stage C1 (Learning-Profile Validation).

Implements Sections 15–18:
- Builds structured learning observations strictly from validated Stage B1 evaluations
  (NEVER sends bloated raw OCR or verbose evaluation payloads to Stage C!).
- Classifies observations into all 10 explicit learning intelligence categories.
- Assigns calibrated evidence_sufficiency (none | limited | moderate | stronger_repeated | conflicting)
  so a single correct MCQ NEVER claims chapter mastery, and unanswered/crossed-out items
  NEVER become confirmed weaknesses!
- Builds the Chapter -> Subtopic TopicLearningMap solving the broad-topic contradiction
  (e.g., Electromagnetism split clearly into demonstrated vs needs-practice vs unassessed subtopics).
- Generates 3–5 prioritized, specific, objective-level ActionableRecommendations with
  inline self-check questions (ZERO fabricated external URLs!).
- Runs mandatory Stage C1 integrity validation across all 12 Section 18 checks and outputs
  learning_profile_validation.json.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from typing import Any, Callable

from app.analysis.bedrock import ModelProfile, estimate_cost_usd
from app.analysis.bedrock import converse as bedrock_converse
from app.analysis.curriculum_classifier import valid_taxonomy_ids
from app.analysis.schemas_v4 import MappedQuestionUnit
from app.analysis.schemas_v4_1 import (
    ActionableRecommendation,
    AnswerEvidenceRecord,
    CurriculumClassification,
    EvidenceConstrainedEvaluation,
    EvidenceSufficiencyV41,
    LearningProfileV41,
    LearningProfileValidationIssue,
    LearningProfileValidationReport,
    MultidimensionalValidationReport,
    ObservationTypeV41,
    StructuredLearningObservation,
    TopicLearningMapChapter,
    TopicSubtopicEntry,
)

STAGE_C_PROMPT_VERSION = "c_v4.1.1"

_MASTERY_OVERCLAIM_RE = re.compile(
    r"\b(complete(?:ly)?\s+master(?:ed|y)|full\s+mastery|thorough\s+mastery|mastered\s+the\s+(?:entire\s+)?chapter)\b",
    re.IGNORECASE,
)
_FAKE_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


from app.analysis.json_safety import safe_parse_llm_json


def _parse_json_object(text: str) -> dict[str, Any]:
    return safe_parse_llm_json(text)


def extract_structured_observations(
    *,
    evaluations: list[EvidenceConstrainedEvaluation],
    mapped_units: list[MappedQuestionUnit],
    evidence_by_qid: dict[str, AnswerEvidenceRecord],
    classifications: dict[str, CurriculumClassification],
) -> list[StructuredLearningObservation]:
    """Deterministically build evidence-grounded StructuredLearningObservations from Stage B1."""
    unit_by_qid = {u.canonical_question_id: u for u in mapped_units}
    observations: list[StructuredLearningObservation] = []
    obs_idx = 0

    for ev in evaluations:
        if not ev.validation_passed:
            continue
        qid = ev.question_id
        unit = unit_by_qid[qid]
        ans_ev = evidence_by_qid[qid]
        cls = classifications.get(qid)
        chapter = cls.chapter if cls else (unit.topics[0] if unit.topics else "General")
        topic = cls.topic if cls else chapter
        subtopic = cls.subtopic if cls else topic
        lo = cls.learning_objective if cls else f"Concepts tested in Q{qid}"
        tid = cls.curriculum_topic_id if cls else f"provisional.{qid}"
        base_ref = f"q:{qid}:evidence_v{ev.evidence_version}"

        # 1. Unanswered or Crossed-Out -> unassessed_learning_objective (NEVER a weakness!)
        if ev.outcome_category in {"unanswered", "crossed_out"}:
            obs_idx += 1
            reason_txt = (
                "The written attempt was crossed out, so no active response could be evaluated."
                if ev.outcome_category == "crossed_out"
                else "No student response was submitted for this question."
            )
            observations.append(
                StructuredLearningObservation(
                    observation_id=f"obs_{obs_idx:03d}",
                    curriculum_topic_id=tid,
                    chapter=chapter,
                    topic=topic,
                    subtopic=subtopic,
                    learning_objective=lo,
                    observation_type="unassessed_learning_objective",
                    description=f"{subtopic} could not be assessed from Q{qid}. {reason_txt}",
                    evidence_refs=[base_ref],
                    supporting_question_ids=[qid],
                    evidence_sufficiency="none",
                    inference_strength="unassessed",
                    validation_status="validated",
                    recommended_action=f"Diagnostic check: ask the student to attempt one short question on {subtopic}.",
                )
            )
            continue

        # 2. Needs review / unresolved transcription -> uncertain_finding_review_required
        if ev.outcome_category == "requires_review" or ans_ev.requires_manual_review:
            obs_idx += 1
            reason_summary = "; ".join(ev.review_reasons[:2] or ans_ev.uncertainty_reasons[:2]) or "Handwriting or correction ambiguity requires confirmation."
            observations.append(
                StructuredLearningObservation(
                    observation_id=f"obs_{obs_idx:03d}",
                    curriculum_topic_id=tid,
                    chapter=chapter,
                    topic=topic,
                    subtopic=subtopic,
                    learning_objective=lo,
                    observation_type="uncertain_finding_review_required",
                    description=f"Q{qid} ({subtopic}) requires verification before drawing a confirmed learning conclusion. {reason_summary}",
                    evidence_refs=[base_ref],
                    supporting_question_ids=[qid],
                    evidence_sufficiency="conflicting",
                    inference_strength="possible_inference",
                    validation_status="provisional",
                    recommended_action=f"Confirm the handwritten response on Q{qid} before finalizing guidance for {subtopic}.",
                )
            )
            continue

        # 3. Correct outcome
        if ev.outcome_category == "correct":
            obs_idx += 1
            is_mcq = unit.question_type == "mcq"
            suff: EvidenceSufficiencyV41 = "limited" if is_mcq else "moderate"
            desc = (
                f"Selected the correct answer on Q{qid} ({subtopic}); single MCQ selection shows recognition rather than full written mastery."
                if is_mcq
                else (
                    ev.concise_verdict
                    or f"Demonstrated conceptual understanding of {subtopic} in Q{qid}."
                )
            )
            observations.append(
                StructuredLearningObservation(
                    observation_id=f"obs_{obs_idx:03d}",
                    curriculum_topic_id=tid,
                    chapter=chapter,
                    topic=topic,
                    subtopic=subtopic,
                    learning_objective=lo,
                    observation_type="demonstrated_understanding",
                    description=desc,
                    evidence_refs=[base_ref],
                    supporting_question_ids=[qid],
                    evidence_sufficiency=suff,
                    inference_strength="direct_evidence",
                    validation_status="validated",
                    recommended_action="",
                )
            )
            continue

        # 4. Partial or Incorrect -> create specific typed observations from validated claims
        emitted_for_q = False
        for claim in ev.claims:
            obs_type: ObservationTypeV41 | None = None
            if claim.claim_type == "misconception":
                obs_type = "evidence_supported_misconception"
            elif claim.claim_type == "calculation_error":
                obs_type = "calculation_difficulty"
            elif claim.claim_type == "application_gap":
                obs_type = "application_difficulty"
            elif claim.claim_type == "reasoning_gap":
                obs_type = "reasoning_difficulty"
            elif claim.claim_type == "learning_gap":
                obs_type = "specific_learning_gap"
            elif claim.claim_type == "presentation_note" and ev.outcome_category == "partial":
                obs_type = "presentation_issue"
            elif claim.claim_type == "demonstrated_concept" and ev.outcome_category == "partial":
                obs_type = "emerging_understanding"

            if obs_type is None:
                continue

            obs_idx += 1
            emitted_for_q = True
            is_mcq = unit.question_type == "mcq"
            observations.append(
                StructuredLearningObservation(
                    observation_id=f"obs_{obs_idx:03d}",
                    curriculum_topic_id=tid,
                    chapter=chapter,
                    topic=topic,
                    subtopic=subtopic,
                    learning_objective=lo,
                    observation_type=obs_type,
                    description=claim.statement,
                    evidence_refs=list(claim.evidence_refs or [base_ref]),
                    supporting_question_ids=[qid],
                    evidence_sufficiency="limited" if is_mcq else "moderate",
                    inference_strength="possible_inference" if claim.is_inference else "direct_evidence",
                    validation_status="validated",
                    recommended_action=ev.what_to_improve or f"Revise {subtopic} ({lo}).",
                    student_belief=ans_ev.final_active_response if obs_type == "evidence_supported_misconception" else "",
                    scientific_principle=ev.expected_answer_summary if obs_type == "evidence_supported_misconception" else "",
                )
            )

        if not emitted_for_q:
            obs_idx += 1
            obs_type = "emerging_understanding" if ev.outcome_category == "partial" else "specific_learning_gap"
            observations.append(
                StructuredLearningObservation(
                    observation_id=f"obs_{obs_idx:03d}",
                    curriculum_topic_id=tid,
                    chapter=chapter,
                    topic=topic,
                    subtopic=subtopic,
                    learning_objective=lo,
                    observation_type=obs_type,
                    description=ev.why_explanation or ev.concise_verdict or f"Needs further practice on {subtopic}.",
                    evidence_refs=[base_ref],
                    supporting_question_ids=[qid],
                    evidence_sufficiency="limited" if unit.question_type == "mcq" else "moderate",
                    inference_strength="direct_evidence",
                    validation_status="validated",
                    recommended_action=ev.what_to_improve or f"Practice {subtopic}.",
                )
            )

    return observations


def build_topic_learning_map(
    *,
    evaluations: list[EvidenceConstrainedEvaluation],
    mapped_units: list[MappedQuestionUnit],
    classifications: dict[str, CurriculumClassification],
) -> list[TopicLearningMapChapter]:
    """Build hierarchical Chapter -> Subtopic map differentiating strengths, gaps, and unassessed areas."""
    unit_by_qid = {u.canonical_question_id: u for u in mapped_units}
    grouped: dict[tuple[str, str], list[tuple[EvidenceConstrainedEvaluation, MappedQuestionUnit, CurriculumClassification | None]]] = defaultdict(list)

    for ev in evaluations:
        qid = ev.question_id
        unit = unit_by_qid[qid]
        cls = classifications.get(qid)
        chapter = cls.chapter if cls else (unit.topics[0] if unit.topics else "General")
        tid = cls.curriculum_topic_id if cls else f"provisional.{qid}"
        grouped[(chapter, tid)].append((ev, unit, cls))

    by_chapter: dict[str, list[TopicSubtopicEntry]] = defaultdict(list)
    for (chapter, tid), items in grouped.items():
        first_cls = items[0][2]
        qids = [ev.question_id for ev, _, _ in items]
        outcomes = [ev.outcome_category for ev, _, _ in items]
        all_mcq = all(u.question_type == "mcq" for _, u, _ in items)
        has_misconception = any(
            any(c.claim_type == "misconception" for c in ev.claims) for ev, _, _ in items
        )

        # Determine subtopic status cleanly without collapsing into generic chapter strength/weakness
        if all(o in {"unanswered", "crossed_out"} for o in outcomes):
            st = "not_assessed"
            suff: EvidenceSufficiencyV41 = "none"
            summary = "Not assessed (unanswered or cancelled attempt)."
        elif any(o == "requires_review" for o in outcomes):
            st = "needs_review"
            suff = "conflicting"
            summary = "Pending verification of handwriting or correction."
        elif all(o == "correct" for o in outcomes):
            st = "correct_selection_only" if all_mcq else "demonstrated"
            suff = "stronger_repeated" if len(items) >= 2 else ("limited" if all_mcq else "moderate")
            summary = (
                "Correct MCQ selection (recognition evidence only)."
                if all_mcq
                else "Demonstrated conceptual understanding."
            )
        elif any(o == "correct" for o in outcomes) and any(o in {"partial", "incorrect"} for o in outcomes):
            st = "mixed"
            suff = "conflicting"
            summary = "Mixed performance across questions in this subtopic."
        elif has_misconception:
            st = "misconception"
            suff = "stronger_repeated" if len(items) >= 2 else "moderate"
            summary = items[0][0].concise_verdict or "Specific misconception observed."
        elif all(o == "partial" for o in outcomes):
            st = "emerging"
            suff = "moderate"
            summary = items[0][0].concise_verdict or "Partial understanding demonstrated; key reasoning missing."
        else:
            st = "needs_practice"
            suff = "stronger_repeated" if len(items) >= 2 else ("limited" if all_mcq else "moderate")
            summary = items[0][0].concise_verdict or "Needs targeted revision and practice."

        by_chapter[chapter].append(
            TopicSubtopicEntry(
                curriculum_topic_id=tid,
                topic=first_cls.topic if first_cls else chapter,
                subtopic=first_cls.subtopic if first_cls else tid,
                learning_objective=first_cls.learning_objective if first_cls else "",
                status=st,  # type: ignore[arg-type]
                evidence_sufficiency=suff,
                supporting_question_ids=qids,
                summary=summary,
            )
        )

    return [
        TopicLearningMapChapter(chapter=ch, subtopics=subs)
        for ch, subs in by_chapter.items()
    ]


def _build_deterministic_recommendations(
    observations: list[StructuredLearningObservation],
) -> list[ActionableRecommendation]:
    """Generate prioritized, specific, objective-level recommendations with inline self-checks."""
    recs: list[ActionableRecommendation] = []
    seen_subtopics: set[str] = set()

    # Order: misconceptions -> specific gaps / calc / reasoning / app -> emerging -> diagnostic unassessed
    priority_order = {
        "evidence_supported_misconception": (0, "high", "conceptual_review"),
        "specific_learning_gap": (1, "high", "conceptual_review"),
        "calculation_difficulty": (1, "high", "calculation_drill"),
        "application_difficulty": (2, "high", "application_practice"),
        "reasoning_difficulty": (2, "high", "worked_example"),
        "emerging_understanding": (3, "medium", "worked_example"),
        "unassessed_learning_objective": (4, "diagnostic", "diagnostic_check"),
    }

    ranked = [o for o in observations if o.observation_type in priority_order]
    ranked.sort(key=lambda o: (priority_order[o.observation_type][0], o.observation_id))

    for obs in ranked:
        key = obs.curriculum_topic_id or obs.subtopic.lower()
        if key in seen_subtopics:
            continue
        seen_subtopics.add(key)
        _, prio, ptype = priority_order[obs.observation_type]
        is_diag = obs.observation_type == "unassessed_learning_objective"

        what = (
            f"Diagnostic check on {obs.subtopic}: {obs.learning_objective}"
            if is_diag
            else f"Strengthen {obs.subtopic}: {obs.learning_objective}"
        )
        why = (
            f"Q{', Q'.join(obs.supporting_question_ids)} could not be assessed, so a quick diagnostic check is needed before deciding whether remedial study is required."
            if is_diag
            else obs.description
        )
        activity = (
            obs.recommended_action
            or (
                f"Complete one short diagnostic question on {obs.subtopic} without looking at notes."
                if is_diag
                else f"Review the core principle behind {obs.subtopic} and write a concise 2-sentence explanation in your own words."
            )
        )
        self_check = (
            f"Quick check ({obs.subtopic}): State the key physical principle and apply it to one concrete example."
            if not is_diag
            else f"Diagnostic prompt ({obs.subtopic}): Try answering Q{obs.supporting_question_ids[0]} step-by-step and check your units/reasoning."
        )
        recs.append(
            ActionableRecommendation(
                recommendation_id=f"rec_{len(recs) + 1:02d}",
                related_observation_ids=[obs.observation_id],
                learning_objective=obs.learning_objective,
                subtopic=obs.subtopic,
                priority=prio,  # type: ignore[arg-type]
                what_to_learn=what,
                why_it_matters=why,
                recommended_activity=activity,
                expected_learning_outcome=f"Accurately apply and explain {obs.subtopic}.",
                suggested_practice_type=ptype,  # type: ignore[arg-type]
                supporting_question_ids=list(obs.supporting_question_ids),
                self_check_question=self_check,
                self_check_hint=obs.scientific_principle[:180] if obs.scientific_principle else "",
            )
        )
        if len(recs) >= 7:
            break
    return recs


def _build_compact_stage_c_prompt(
    observations: list[StructuredLearningObservation],
    topic_map: list[TopicLearningMapChapter],
    limitations: list[str],
    *,
    subject: str,
) -> str:
    compact_obs = [
        {
            "observation_id": o.observation_id,
            "subtopic": o.subtopic,
            "learning_objective": o.learning_objective,
            "type": o.observation_type,
            "questions": o.supporting_question_ids,
            "sufficiency": o.evidence_sufficiency,
            "description": o.description[:220],
            "scientific_principle": o.scientific_principle[:180],
        }
        for o in observations
    ]
    return f"""[PROMPT_VERSION={STAGE_C_PROMPT_VERSION} | ROLE=EDUCATIONAL_LEARNING_INTELLIGENCE_SYNTHESIZER]
Synthesize a concise, plain-language, high-craft learning plan for a {subject or 'science'} student strictly from the VALIDATED Stage B1 observations below.

STRICT RULES:
1. NEVER invent observations, scores, mastery percentages, or external URLs/websites!
2. NEVER claim chapter mastery from a single MCQ.
3. NEVER treat "unassessed_learning_objective" or "uncertain_finding_review_required" as a confirmed weakness — label unassessed recommendations as "diagnostic".
4. Recommendations MUST target specific subtopics/learning objectives (NEVER generic "Practice Electromagnetism").
5. Keep executive_summary to 2 crisp sentences and top_next_action to 1 direct actionable sentence.
6. Return 3 to 5 prioritized recommendations with short, specific inline "self_check_question" prompts.
7. NEVER invent or guess "supporting_question_ids" — copy the EXACT "questions" array from the linked "related_observation_ids" entries.

VALIDATED OBSERVATIONS:
{json.dumps(compact_obs, ensure_ascii=False, indent=2)}

LIMITATIONS:
{json.dumps(limitations, ensure_ascii=False)}

Return ONE compact JSON object only (no markdown fences):
{{
  "executive_summary": "2 clear sentences grounded strictly in the observations",
  "top_next_action": "1 specific highest-impact next action sentence",
  "recommendations": [
    {{
      "related_observation_ids": ["obs_id_from_above"],
      "subtopic": "...",
      "learning_objective": "...",
      "priority": "high|medium|diagnostic",
      "what_to_learn": "specific objective",
      "why_it_matters": "1 concise sentence grounded in question evidence",
      "recommended_activity": "concrete study/practice action",
      "expected_learning_outcome": "measurable outcome",
      "suggested_practice_type": "conceptual_review|worked_example|application_practice|calculation_drill|diagram_practice|diagnostic_check",
      "supporting_question_ids": ["exact_question_id_from_linked_observation"],
      "self_check_question": "1 concise self-check question",
      "self_check_hint": "short scientific check hint"
    }}
  ]
}}
"""


def generate_learning_profile_v4_1(
    *,
    evaluations: list[EvidenceConstrainedEvaluation],
    mapped_units: list[MappedQuestionUnit],
    evidence_by_qid: dict[str, AnswerEvidenceRecord],
    classifications: dict[str, CurriculumClassification],
    multidim_validation: MultidimensionalValidationReport,
    subject: str = "Physics",
    client: Any = None,
    model_profile: ModelProfile | None = None,
    debug_calls: list[dict[str, Any]] | None = None,
    invoke_fn: Callable[[str, list[tuple[str, bytes, str]], int, str], dict[str, Any]] | None = None,
) -> tuple[LearningProfileV41, list[StructuredLearningObservation]]:
    """Run Stage C using compact validated Stage B1 observations (slashing prompt size vs V4)."""
    calls = debug_calls if debug_calls is not None else []
    observations = extract_structured_observations(
        evaluations=evaluations,
        mapped_units=mapped_units,
        evidence_by_qid=evidence_by_qid,
        classifications=classifications,
    )
    topic_map = build_topic_learning_map(
        evaluations=evaluations,
        mapped_units=mapped_units,
        classifications=classifications,
    )

    limitations: list[str] = []
    unanswered_qids = [e.question_id for e in evaluations if e.outcome_category == "unanswered"]
    crossed_qids = [e.question_id for e in evaluations if e.outcome_category == "crossed_out"]
    review_qids = [e.question_id for e in evaluations if e.outcome_category == "requires_review" or e.needs_teacher_review]

    if unanswered_qids:
        unans_chapters = sorted({classifications[q].chapter for q in unanswered_qids if q in classifications and classifications[q].chapter})
        ch_note = f" ({', '.join(unans_chapters)})" if unans_chapters else ""
        limitations.append(
            f"{len(unanswered_qids)} question(s) were unanswered (Q{', Q'.join(unanswered_qids)}){ch_note}, so those learning objectives could not be assessed."
        )
    if crossed_qids:
        limitations.append(
            f"{len(crossed_qids)} response(s) were crossed out by the student (Q{', Q'.join(crossed_qids)}) and excluded from confirmed misconceptions."
        )
    if review_qids:
        limitations.append(
            f"{len(review_qids)} response(s) require verification (Q{', Q'.join(review_qids)}) before final teacher sign-off."
        )
    if any(
        u.question_type == "mcq" and e.outcome_category == "correct"
        for u, e in zip(mapped_units, evaluations, strict=False)
    ):
        limitations.append(
            "Correct MCQ selections confirm option recognition only; written derivation steps were not shown."
        )

    provisional_reasons: list[str] = []
    if multidim_validation.is_provisional:
        provisional_reasons.append(f"Stage A4 readiness is '{multidim_validation.evaluation_readiness}'.")
    if review_qids:
        provisional_reasons.append(f"Q{', Q'.join(review_qids)} flagged for teacher verification.")
    is_provisional = bool(provisional_reasons)

    # Default deterministic synthesis (safe fallback + zero-LLM baseline)
    recs = _build_deterministic_recommendations(observations)
    strengths = [o for o in observations if o.observation_type == "demonstrated_understanding"]
    gaps = [
        o for o in observations
        if o.observation_type in {
            "evidence_supported_misconception",
            "specific_learning_gap",
            "calculation_difficulty",
            "application_difficulty",
            "reasoning_difficulty",
        }
    ]
    exec_summary = (
        f"Across {len(evaluations)} assessable question units, the student showed supported understanding in "
        f"{len(strengths)} objective(s) and targeted learning gaps in {len(gaps)} objective(s)."
        + (f" {len(unanswered_qids) + len(crossed_qids)} item(s) could not be assessed." if (unanswered_qids or crossed_qids) else "")
    )
    top_next = (
        f"Start by revising {recs[0].subtopic}: {recs[0].recommended_activity}"
        if recs
        else "Review the question-by-question evidence with your teacher."
    )

    # Compact single LLM call to polish executive summary, top_next_action, and inline self-checks
    llm_enabled = invoke_fn is not None or (client is not None and model_profile is not None)
    if llm_enabled and observations:
        prompt = _build_compact_stage_c_prompt(observations, topic_map, limitations, subject=subject)
        t0 = time.monotonic()
        try:
            if invoke_fn is not None:
                res = invoke_fn(prompt, [], 1800, "stage_c_learning_intelligence")
            else:
                assert model_profile is not None
                res = bedrock_converse(
                    client,
                    model_profile,
                    prompt=prompt,
                    images=[],
                    max_tokens=1800,
                    stage="stage_c_learning_intelligence",
                )
            latency_ms = round((time.monotonic() - t0) * 1000, 1)
            usage = res.get("usage") or {}
            provider = model_profile.provider if model_profile else "mock"
            calls.append(
                {
                    "stage": "stage_c_learning_intelligence",
                    "prompt_version": STAGE_C_PROMPT_VERSION,
                    "model_id": res.get("model_id") or (model_profile.model_id if model_profile else "mock"),
                    "model_key": res.get("model_key") or (model_profile.key if model_profile else "mock"),
                    "stopReason": res.get("stopReason"),
                    "usage": usage,
                    "image_count": 0,
                    "latency_ms": latency_ms,
                    "estimated_cost_usd": estimate_cost_usd(provider, usage),
                }
            )
            parsed = _parse_json_object(res.get("text") or "")
            if parsed.get("executive_summary"):
                exec_summary = str(parsed["executive_summary"]).strip()
            if parsed.get("top_next_action"):
                top_next = str(parsed["top_next_action"]).strip()
            raw_recs = parsed.get("recommendations") or []
            if isinstance(raw_recs, list) and raw_recs:
                obs_by_id = {o.observation_id: o for o in observations}
                llm_recs: list[ActionableRecommendation] = []
                valid_ptypes = {
                    "conceptual_review",
                    "worked_example",
                    "application_practice",
                    "calculation_drill",
                    "diagram_practice",
                    "diagnostic_check",
                }
                for idx, item in enumerate(raw_recs[:6], start=1):
                    if not isinstance(item, dict):
                        continue
                    rel_ids = [
                        str(x)
                        for x in (item.get("related_observation_ids") or [])
                        if str(x) in obs_by_id
                        and obs_by_id[str(x)].observation_type != "uncertain_finding_review_required"
                    ]
                    # V4.1.1: Deterministically derive supporting_question_ids from linked observations
                    # (NEVER trust LLM-generated question IDs when related_observation_ids are present!)
                    if rel_ids:
                        qids = list(
                            dict.fromkeys(
                                q for oid in rel_ids for q in obs_by_id[oid].supporting_question_ids
                            )
                        )
                    else:
                        qids = [str(x) for x in (item.get("supporting_question_ids") or []) if str(x).strip()]
                    prio = str(item.get("priority") or "high").strip().lower()
                    if prio not in {"high", "medium", "diagnostic"}:
                        prio = "high"
                    ptype = str(item.get("suggested_practice_type") or "conceptual_review").strip().lower()
                    if ptype not in valid_ptypes:
                        ptype = "conceptual_review"
                    llm_recs.append(
                        ActionableRecommendation(
                            recommendation_id=f"rec_{idx:02d}",
                            related_observation_ids=rel_ids,
                            learning_objective=str(item.get("learning_objective") or "").strip() or (obs_by_id[rel_ids[0]].learning_objective if rel_ids else ""),
                            subtopic=str(item.get("subtopic") or "").strip() or (obs_by_id[rel_ids[0]].subtopic if rel_ids else ""),
                            priority=prio,  # type: ignore[arg-type]
                            what_to_learn=str(item.get("what_to_learn") or "").strip(),
                            why_it_matters=str(item.get("why_it_matters") or "").strip(),
                            recommended_activity=str(item.get("recommended_activity") or "").strip(),
                            expected_learning_outcome=str(item.get("expected_learning_outcome") or "").strip(),
                            suggested_practice_type=ptype,  # type: ignore[arg-type]
                            supporting_question_ids=qids,
                            self_check_question=str(item.get("self_check_question") or "").strip(),
                            self_check_hint=str(item.get("self_check_hint") or "").strip(),
                        )
                    )
                if llm_recs:
                    recs = llm_recs
        except Exception:
            # Keep deterministic synthesis safely on LLM failure
            pass

    profile = LearningProfileV41(
        is_provisional=is_provisional,
        provisional_reasons=provisional_reasons,
        executive_summary=exec_summary,
        top_next_action=top_next,
        observations=observations,
        topic_learning_map=topic_map,
        recommendations=recs,
        assessment_limitations=limitations,
    )
    return profile, observations


# ---------------------------------------------------------------------------
# Stage C1 — Learning-Profile Integrity Validation (Section 18)
# ---------------------------------------------------------------------------


def validate_learning_profile_c1(
    *,
    profile: LearningProfileV41,
    evaluations: list[EvidenceConstrainedEvaluation],
    mapped_units: list[MappedQuestionUnit],
    multidim_validation: MultidimensionalValidationReport,
    taxonomy: dict[str, Any] | None = None,
) -> tuple[LearningProfileV41, LearningProfileValidationReport]:
    """Validate every observation and recommendation against all 12 Section 18 checks."""
    out = profile.model_copy(deep=True)
    eval_by_qid = {e.question_id: e for e in evaluations}
    unit_by_qid = {u.canonical_question_id: u for u in mapped_units}
    known_tax_ids = valid_taxonomy_ids(taxonomy)
    issues: list[LearningProfileValidationIssue] = []

    weakness_types = {
        "specific_learning_gap",
        "evidence_supported_misconception",
        "calculation_difficulty",
        "application_difficulty",
        "reasoning_difficulty",
    }

    validated_obs: list[StructuredLearningObservation] = []
    rejected_count = 0

    for obs in out.observations:
        reject = False

        # 1. All referenced questions exist & passed Stage B1
        valid_qids = [q for q in obs.supporting_question_ids if q in eval_by_qid]
        if not valid_qids:
            issues.append(
                LearningProfileValidationIssue(
                    rule_code="INVALID_QUESTION_REFERENCE",
                    severity="error",
                    message=f"Observation '{obs.observation_id}' references unknown question(s): {obs.supporting_question_ids}.",
                    affected_id=obs.observation_id,
                    repaired=True,
                )
            )
            reject = True
        elif any(not eval_by_qid[q].validation_passed for q in valid_qids):
            issues.append(
                LearningProfileValidationIssue(
                    rule_code="UNVALIDATED_STAGE_B_SOURCE",
                    severity="error",
                    message=f"Observation '{obs.observation_id}' relies on unvalidated Stage B evaluation.",
                    affected_id=obs.observation_id,
                    repaired=True,
                )
            )
            reject = True

        # 2. Evidence references present
        if not reject and not obs.evidence_refs:
            obs.evidence_refs = [f"q:{valid_qids[0]}:evidence_v{eval_by_qid[valid_qids[0]].evidence_version}"]
            issues.append(
                LearningProfileValidationIssue(
                    rule_code="MISSING_OBSERVATION_EVIDENCE_REF",
                    severity="warning",
                    message=f"Backfilled evidence reference on observation '{obs.observation_id}'.",
                    affected_id=obs.observation_id,
                    repaired=True,
                )
            )

        # 3. Topic ID valid (either controlled taxonomy ID or explicitly provisional.*)
        if not reject and known_tax_ids and obs.curriculum_topic_id not in known_tax_ids and not obs.curriculum_topic_id.startswith("provisional."):
            issues.append(
                LearningProfileValidationIssue(
                    rule_code="INVALID_TAXONOMY_ID",
                    severity="error",
                    message=f"Observation '{obs.observation_id}' used unknown taxonomy ID '{obs.curriculum_topic_id}'.",
                    affected_id=obs.observation_id,
                    repaired=True,
                )
            )
            obs.curriculum_topic_id = f"provisional.{re.sub(r'[^a-z0-9]+', '_', obs.subtopic.lower()).strip('_') or 'general'}"
            obs.validation_status = "provisional"

        # 4. Unanswered / crossed-out questions MUST NEVER become confirmed weaknesses
        if not reject and obs.observation_type in weakness_types:
            if all(eval_by_qid[q].outcome_category in {"unanswered", "crossed_out"} for q in valid_qids):
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="UNANSWERED_BECAME_WEAKNESS",
                        severity="error",
                        message=f"Observation '{obs.observation_id}' converted unanswered/crossed-out Q{valid_qids} into '{obs.observation_type}'.",
                        affected_id=obs.observation_id,
                        repaired=True,
                    )
                )
                obs.observation_type = "unassessed_learning_objective"
                obs.evidence_sufficiency = "none"
                obs.inference_strength = "unassessed"

        # 5. Unresolved transcription must NEVER generate confirmed findings
        if not reject and obs.observation_type in (weakness_types | {"demonstrated_understanding"}):
            if any(eval_by_qid[q].outcome_category == "requires_review" for q in valid_qids):
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="UNRESOLVED_TRANSCRIPTION_CONFIRMED_FINDING",
                        severity="error",
                        message=f"Observation '{obs.observation_id}' drew confirmed finding from review-required Q{valid_qids}.",
                        affected_id=obs.observation_id,
                        repaired=True,
                    )
                )
                obs.observation_type = "uncertain_finding_review_required"
                obs.validation_status = "provisional"
                obs.evidence_sufficiency = "conflicting"

        # 6. Single correct MCQ must NOT overclaim mastery
        if not reject and obs.observation_type == "demonstrated_understanding":
            all_single_mcq = len(valid_qids) == 1 and unit_by_qid[valid_qids[0]].question_type == "mcq"
            if all_single_mcq and (obs.evidence_sufficiency != "limited" or _MASTERY_OVERCLAIM_RE.search(obs.description)):
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="MCQ_MASTERY_OVERCLAIM",
                        severity="warning",
                        message=f"Downgraded single-MCQ observation '{obs.observation_id}' to limited recognition evidence.",
                        affected_id=obs.observation_id,
                        repaired=True,
                    )
                )
                obs.evidence_sufficiency = "limited"
                obs.description = _MASTERY_OVERCLAIM_RE.sub("correct answer selection", obs.description)

        # 7. Calculation difficulty / strength must have working evidence
        if not reject and obs.observation_type == "calculation_difficulty":
            if all(unit_by_qid[q].question_type == "mcq" for q in valid_qids):
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="CALCULATION_CLAIM_WITHOUT_WORKING",
                        severity="warning",
                        message=f"Reclassified MCQ-only calculation observation '{obs.observation_id}' as specific_learning_gap.",
                        affected_id=obs.observation_id,
                        repaired=True,
                    )
                )
                obs.observation_type = "specific_learning_gap"

        if reject:
            rejected_count += 1
        else:
            validated_obs.append(obs)

    out.observations = validated_obs
    valid_obs_ids = {o.observation_id for o in validated_obs}
    obs_by_id = {o.observation_id: o for o in validated_obs}

    # Validate recommendations (grounding, deterministic QID-to-observation alignment, no fabricated URLs, diagnostic label for unassessed)
    validated_recs: list[ActionableRecommendation] = []
    unassessed_qids = {q for q, e in eval_by_qid.items() if e.outcome_category in {"unanswered", "crossed_out"}}
    review_qids_set = {q for q, e in eval_by_qid.items() if e.outcome_category == "requires_review"}
    for rec in out.recommendations:
        # Remove fabricated URLs
        for field_name in ("what_to_learn", "why_it_matters", "recommended_activity", "self_check_question", "self_check_hint"):
            val = getattr(rec, field_name)
            if val and _FAKE_URL_RE.search(val):
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="FABRICATED_EXTERNAL_URL",
                        severity="error",
                        message=f"Removed external URL from recommendation '{rec.recommendation_id}.{field_name}'.",
                        affected_id=rec.recommendation_id,
                        repaired=True,
                    )
                )
                setattr(rec, field_name, _FAKE_URL_RE.sub("[internal practice]", val))

        rec.supporting_question_ids = [q for q in rec.supporting_question_ids if q in eval_by_qid]
        rec.related_observation_ids = [oid for oid in rec.related_observation_ids if oid in valid_obs_ids]

        # V4.1.1 Mandatory Check: Recommendation supporting_question_ids MUST match linked observations deterministically!
        if rec.related_observation_ids:
            derived_qids = list(
                dict.fromkeys(
                    q
                    for oid in rec.related_observation_ids
                    for q in obs_by_id[oid].supporting_question_ids
                    if q in eval_by_qid
                )
            )
            if derived_qids and rec.supporting_question_ids != derived_qids:
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="RECOMMENDATION_QID_OBSERVATION_MISMATCH",
                        severity="error",
                        message=(
                            f"Recommendation '{rec.recommendation_id}' listed supporting_question_ids="
                            f"{rec.supporting_question_ids} but linked observations {rec.related_observation_ids} "
                            f"correspond to {derived_qids}; repaired deterministically."
                        ),
                        affected_id=rec.recommendation_id,
                        repaired=True,
                    )
                )
                rec.supporting_question_ids = derived_qids

            # Block confirmed learning-gap recommendations drawn exclusively from review-required items
            if all(obs_by_id[oid].observation_type == "uncertain_finding_review_required" for oid in rec.related_observation_ids):
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="REVIEW_REQUIRED_RECOMMENDATION_BLOCKED",
                        severity="error",
                        message=f"Dropped recommendation '{rec.recommendation_id}' based solely on unresolved review-required observations.",
                        affected_id=rec.recommendation_id,
                        repaired=True,
                    )
                )
                continue

        if not rec.supporting_question_ids and not rec.related_observation_ids:
            issues.append(
                LearningProfileValidationIssue(
                    rule_code="UNGROUNDED_RECOMMENDATION",
                    severity="error",
                    message=f"Dropped recommendation '{rec.recommendation_id}' with no valid observation or question reference.",
                    affected_id=rec.recommendation_id,
                    repaired=True,
                )
            )
            continue

        # Block recommendations pointing exclusively to review-required questions
        if rec.supporting_question_ids and all(q in review_qids_set for q in rec.supporting_question_ids):
            issues.append(
                LearningProfileValidationIssue(
                    rule_code="REVIEW_REQUIRED_RECOMMENDATION_BLOCKED",
                    severity="error",
                    message=f"Dropped recommendation '{rec.recommendation_id}' pointing solely to review-required question(s) {rec.supporting_question_ids}.",
                    affected_id=rec.recommendation_id,
                    repaired=True,
                )
            )
            continue

        # Ensure unassessed-only recommendations are explicitly labelled diagnostic
        if rec.supporting_question_ids and all(q in unassessed_qids for q in rec.supporting_question_ids):
            if rec.priority != "diagnostic":
                rec.priority = "diagnostic"
                rec.suggested_practice_type = "diagnostic_check"
                issues.append(
                    LearningProfileValidationIssue(
                        rule_code="UNASSESSED_RECOMMENDATION_NOT_DIAGNOSTIC",
                        severity="warning",
                        message=f"Relabelled unassessed recommendation '{rec.recommendation_id}' as diagnostic.",
                        affected_id=rec.recommendation_id,
                        repaired=True,
                    )
                )

        validated_recs.append(rec)
    out.recommendations = validated_recs

    # Check provisional propagation
    if multidim_validation.is_provisional or any(e.needs_teacher_review for e in evaluations):
        if not out.is_provisional:
            out.is_provisional = True
            out.provisional_reasons.append("Propagated provisional flag from Stage A4 / Stage B review requirements.")
            issues.append(
                LearningProfileValidationIssue(
                    rule_code="PROVISIONAL_FLAG_PROPAGATED",
                    severity="warning",
                    message="Set learning profile is_provisional=True to match upstream review flags.",
                    repaired=True,
                )
            )

    if _MASTERY_OVERCLAIM_RE.search(out.executive_summary):
        out.executive_summary = _MASTERY_OVERCLAIM_RE.sub("demonstrated understanding", out.executive_summary)

    status = (
        "provisional"
        if out.is_provisional
        else ("passed_after_repair" if issues else "passed")
    )
    report = LearningProfileValidationReport(
        validation_status=status,  # type: ignore[arg-type]
        total_observations_in=len(profile.observations),
        validated_observations_out=len(out.observations),
        rejected_observations=rejected_count,
        total_recommendations_out=len(out.recommendations),
        issues=issues,
    )
    return out, report
