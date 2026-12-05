"""Stage A3: Hybrid 4-level question-answer mapping engine.

Maps independently extracted student answers (Stage A2) onto an immutable,
verified hierarchical question inventory (Stage A1) using four ordered layers:
  Level 1: Exact canonical identifier matching (unambiguous assessable units only)
  Level 2: Contextual & structural mapping (parent-child disambiguation, neighbour
           bracketing, section scoping, continuations)
  Level 3: Restricted LLM semantic candidate resolution (closed candidate set only)
  Level 4: Targeted multimodal visual resolution (original page image inspection)

Non-negotiable invariants:
- Question inventory is strictly immutable during mapping (verified via SHA-256 hash).
- Reliable explicit question identifiers are NEVER overridden by semantic similarity.
- Every extracted answer block is conserved (mapped, merged continuation, or explicit
  unmapped/unresolved — never silently discarded).
- No accidental reuse of one answer across unrelated questions.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.analysis.schemas_v4 import (
    AnswerBlock,
    AnswerInventoryV4,
    AnswerStateV4,
    ConfidenceIndicator,
    MappedQuestionUnit,
    MappingCandidate,
    MappingMethod,
    MappingResultV4,
    QuestionInventoryV4,
    QuestionUnit,
)
from app.analysis.visual_verifier import VisualVerifier

_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "to", "for", "with", "is", "are", "was",
    "were", "be", "and", "or", "by", "as", "at", "from", "it", "this", "that",
    "which", "what", "how", "why", "state", "give", "find", "write", "explain",
}


def _meaningful_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS}


def _has_valid_answer_evidence(ans: AnswerBlock) -> bool:
    return bool(
        (ans.answer_text_final or "").strip()
        or (ans.visual_transcription or "").strip()
        or (ans.answer_text_normalized or "").strip()
        or (ans.answer_text_raw or "").strip()
        or ans.image_assets
        or ans.math_expressions
        or ans.crossed_out_content
    )


def _score_child_overlap(ans: AnswerBlock, child: QuestionUnit) -> tuple[float, list[str]]:
    """Compute lexical + structural alignment between a parent-labeled answer and a child unit."""
    ans_text = (ans.answer_text_final or ans.answer_text_normalized or ans.answer_text_raw or "").strip().lower()
    child_text = (child.question_text_verified or child.question_text_raw or "").strip().lower()
    evidence: list[str] = []
    score = 0.0

    # Prefix phrase match (e.g., student started copying "The principle on" -> "The principle on which...")
    ans_clean = re.sub(r"[^a-z0-9\s]", " ", ans_text)
    child_clean = re.sub(r"[^a-z0-9\s]", " ", child_text)
    ans_words = [w for w in ans_clean.split() if w]
    child_words = [w for w in child_clean.split() if w]
    if len(ans_words) >= 2 and child_words[: len(ans_words)] == ans_words:
        score += 5.0
        evidence.append(f"Answer starts with exact prefix of Q{child.canonical_question_id} wording.")
    elif len(ans_words) >= 2 and " ".join(ans_words[:3]) in child_clean:
        score += 3.5
        evidence.append(f"Answer phrase '{' '.join(ans_words[:3])}' appears verbatim in Q{child.canonical_question_id}.")

    # Meaningful token overlap
    ans_toks = _meaningful_tokens(ans_text)
    child_toks = _meaningful_tokens(child_text)
    shared = sorted(ans_toks & child_toks)
    if shared:
        score += len(shared) * 1.5
        evidence.append(f"Shared key terms with Q{child.canonical_question_id}: {', '.join(shared[:5])}.")

    # Graphical MCQ alignment
    if ans.image_assets and child.question_type == "mcq" and any(o.image_assets for o in child.options):
        score += 2.0
        evidence.append(f"Student drawing aligns with graphical MCQ options of Q{child.canonical_question_id}.")

    return score, evidence


def map_answers_to_questions(
    questions: QuestionInventoryV4,
    answers: AnswerInventoryV4,
    *,
    input_mode: str = "separate",
    verifier: VisualVerifier | None = None,
    answer_page_renders: dict[int, Path] | None = None,
    mapping_version: int = 1,
) -> MappingResultV4:
    """Stage A3 entry point: 4-level hybrid mapping onto an immutable QuestionInventoryV4."""
    # Verify question inventory immutability before starting
    expected_hash = questions.immutable_hash or questions.compute_immutable_hash()
    actual_hash = questions.compute_immutable_hash()
    if questions.immutable_hash and actual_hash != questions.immutable_hash:
        raise ValueError(
            "Question inventory hash mismatch before Stage A3; inventory was mutated."
        )

    assessable_by_id: dict[str, QuestionUnit] = {
        u.canonical_question_id: u for u in questions.assessable_units
    }
    parent_by_id: dict[str, QuestionUnit] = {
        p.canonical_question_id: p for p in questions.parent_questions
    }
    children_by_parent: dict[str, list[QuestionUnit]] = {}
    for u in questions.assessable_units:
        if u.parent_question_id:
            children_by_parent.setdefault(u.parent_question_id, []).append(u)

    # Secondary index: bare (section-stripped) ID -> list of matching canonical IDs
    bare_index: dict[str, list[str]] = {}
    for cid, u in assessable_by_id.items():
        bare = cid.split(".", 1)[1] if (u.section_id and cid.startswith(f"{u.section_id}.")) else cid
        bare_index.setdefault(bare, []).append(cid)

    candidates: list[MappingCandidate] = []
    assigned_answers_by_q: dict[str, list[tuple[AnswerBlock, MappingCandidate]]] = {
        u.canonical_question_id: [] for u in questions.assessable_units
    }
    answer_to_q: dict[str, str] = {}
    merged_continuations: dict[str, str] = {}
    unmapped_answers: list[str] = []
    mapping_warnings: list[str] = []
    strategy_counts: dict[str, int] = {
        "exact_id": 0,
        "contextual": 0,
        "semantic_llm": 0,
        "visual_resolution": 0,
        "unresolved": 0,
    }

    for ans_idx, ans in enumerate(answers.answers):
        norm_lbl = (ans.normalized_question_label or "").strip()
        det_lbl = (ans.detected_question_label or "").strip()

        # Check explicit continuation first (Level 2)
        if ans.continuation_of and ans.continuation_of in answer_to_q:
            target_qid = answer_to_q[ans.continuation_of]
            cand = MappingCandidate(
                answer_id=ans.answer_id,
                detected_label=det_lbl,
                normalized_label=norm_lbl,
                candidate_question_ids=[target_qid],
                selected_question_id=target_qid,
                mapping_method="contextual",
                supporting_evidence=[f"Explicit continuation of {ans.continuation_of} (mapped to Q{target_qid})."],
                confidence_indicator="high",
                visual_verification_used=ans.visual_verification_used,
            )
            candidates.append(cand)
            assigned_answers_by_q[target_qid].append((ans, cand))
            answer_to_q[ans.answer_id] = target_qid
            merged_continuations[ans.answer_id] = target_qid
            strategy_counts["contextual"] += 1
            continue

        # ---------------------------------------------------------------
        # LEVEL 1: Exact canonical identifier matching (reliability-aware!)
        # ---------------------------------------------------------------
        id_cand_meta = ans.identifier_candidates if isinstance(ans.identifier_candidates, dict) else {}
        id_status = str(id_cand_meta.get("identifier_status") or "unambiguous")
        cand_qids_from_a2 = [
            str(cid) for cid in (id_cand_meta.get("candidate_question_ids") or []) if str(cid) in assessable_by_id
        ]

        exact_target: str | None = None
        if norm_lbl in assessable_by_id:
            exact_target = norm_lbl
        elif ans.detected_section_label and f"{ans.detected_section_label}.{norm_lbl}" in assessable_by_id:
            exact_target = f"{ans.detected_section_label}.{norm_lbl}"
        elif norm_lbl in bare_index and len(bare_index[norm_lbl]) == 1:
            exact_target = bare_index[norm_lbl][0]

        # NEVER fire blind Level 1 exact_id when Stage A2 flagged the identifier as ambiguous
        # with multiple existing exam candidates (e.g. "4)" -> ["5.ii", "4"] or "11)" when Q11 exists)!
        level1_reliable = (
            ans.identifier_confidence == "high"
            or (ans.identifier_confidence == "medium" and id_status != "ambiguous")
            or (id_status == "visually_verified")
        )
        if (
            exact_target is not None
            and level1_reliable
            and _has_valid_answer_evidence(ans)
        ):
            target_unit = assessable_by_id[exact_target]
            # Verify parent & section compatibility
            parent_ok = True
            if ans.detected_parent_label and target_unit.parent_question_id:
                ans_p = ans.detected_parent_label.split(".")[-1]
                unit_p = target_unit.parent_question_id.split(".")[-1]
                parent_ok = ans_p == unit_p
            if parent_ok:
                # Note: Critical Mapping Rule — NEVER override a reliable explicit identifier!
                if assigned_answers_by_q[exact_target]:
                    mapping_warnings.append(
                        f"Multiple answer blocks carry explicit label '{exact_target}'; retaining both as repeated/multi-part evidence."
                    )
                cand = MappingCandidate(
                    answer_id=ans.answer_id,
                    detected_label=det_lbl,
                    normalized_label=norm_lbl,
                    candidate_question_ids=[exact_target],
                    selected_question_id=exact_target,
                    mapping_method="exact_id",
                    supporting_evidence=[
                        f"Exact unambiguous identifier match '{norm_lbl}' -> Q{exact_target} (identifier_confidence={ans.identifier_confidence}, status={id_status})."
                    ],
                    confidence_indicator=ans.identifier_confidence,
                    visual_verification_used=ans.visual_verification_used,
                )
                candidates.append(cand)
                assigned_answers_by_q[exact_target].append((ans, cand))
                answer_to_q[ans.answer_id] = exact_target
                strategy_counts["exact_id"] += 1
                continue

        # ---------------------------------------------------------------
        # LEVEL 2: Contextual & structural mapping (including A2 candidate disambiguation!)
        # ---------------------------------------------------------------
        # Case 2.0: Ambiguous identifier candidates from Stage A2 (e.g. "11)" -> ["2.ii", "11"], "4)" -> ["5.ii", "4"])
        if id_status == "ambiguous" and cand_qids_from_a2 and _has_valid_answer_evidence(ans):
            if len(cand_qids_from_a2) == 1:
                only_qid = cand_qids_from_a2[0]
                target_unit = assessable_by_id[only_qid]
                score, extra_ev = _score_child_overlap(ans, target_unit)
                cand = MappingCandidate(
                    answer_id=ans.answer_id,
                    detected_label=det_lbl,
                    normalized_label=norm_lbl,
                    candidate_question_ids=list(cand_qids_from_a2),
                    selected_question_id=only_qid,
                    mapping_method="contextual",
                    supporting_evidence=[
                        f"Only one ambiguous candidate '{only_qid}' exists in the verified question inventory (other candidate absent)."
                    ]
                    + extra_ev,
                    confidence_indicator="high" if ans.visual_verification_used else "medium",
                    requires_review=not ans.visual_verification_used,
                    visual_verification_used=ans.visual_verification_used,
                )
                candidates.append(cand)
                assigned_answers_by_q[only_qid].append((ans, cand))
                answer_to_q[ans.answer_id] = only_qid
                strategy_counts["contextual"] += 1
                continue

            # Multiple valid exam candidates exist (e.g. Q5.ii vs Q4 for OCR "4)"):
            # Score by active parent continuity + section compatibility + lexical overlap!
            prev_parent = None
            if ans_idx > 0 and answers.answers[ans_idx - 1].answer_id in answer_to_q:
                prev_q = assessable_by_id[answer_to_q[answers.answers[ans_idx - 1].answer_id]]
                prev_parent = prev_q.parent_question_id or prev_q.canonical_question_id
            next_parent = None
            if ans_idx + 1 < len(answers.answers):
                next_parent = answers.answers[ans_idx + 1].detected_parent_label

            scored_ambig: list[tuple[str, float, list[str]]] = []
            for cqid in cand_qids_from_a2:
                cunit = assessable_by_id[cqid]
                sc, evs = _score_child_overlap(ans, cunit)
                c_parent = cunit.parent_question_id or cunit.canonical_question_id
                if prev_parent and c_parent == prev_parent:
                    sc += 3.0
                    evs.append(f"Continues active parent Q{prev_parent} from immediately preceding answer.")
                if next_parent and c_parent == next_parent:
                    sc += 2.0
                    evs.append(f"Matches active parent Q{next_parent} of immediately following answer.")
                if ans.detected_section_label and cunit.section_id and ans.detected_section_label == cunit.section_id:
                    sc += 0.5
                if not assigned_answers_by_q[cqid]:
                    sc += 0.5
                scored_ambig.append((cqid, sc, evs))

            scored_ambig.sort(key=lambda x: x[1], reverse=True)
            best_qid, best_sc, best_ev = scored_ambig[0]
            second_sc = scored_ambig[1][1] if len(scored_ambig) > 1 else 0.0
            if best_sc >= 2.5 and best_sc >= second_sc + 1.5:
                cand = MappingCandidate(
                    answer_id=ans.answer_id,
                    detected_label=det_lbl,
                    normalized_label=norm_lbl,
                    candidate_question_ids=list(cand_qids_from_a2),
                    selected_question_id=best_qid,
                    mapping_method="contextual",
                    supporting_evidence=[
                        f"Resolved ambiguous identifier '{det_lbl}' among {cand_qids_from_a2} -> Q{best_qid} (score={best_sc:.1f} vs {second_sc:.1f})."
                    ]
                    + best_ev,
                    confidence_indicator="high" if ans.visual_verification_used else "medium",
                    requires_review=not ans.visual_verification_used,
                    visual_verification_used=ans.visual_verification_used,
                )
                candidates.append(cand)
                assigned_answers_by_q[best_qid].append((ans, cand))
                answer_to_q[ans.answer_id] = best_qid
                strategy_counts["contextual"] += 1
                continue
            # Otherwise fall through to Level 3/4 restricted to cand_qids_from_a2!
            restricted_candidates_from_ambig = [assessable_by_id[cqid] for cqid in cand_qids_from_a2]
        else:
            restricted_candidates_from_ambig = []

        # Case 2A: Low-confidence inferred sub-label (e.g. 1.ii bracketed between 1.i and 1.iii)
        if exact_target is not None and ans.identifier_confidence == "low" and not restricted_candidates_from_ambig and _has_valid_answer_evidence(ans):
            target_unit = assessable_by_id[exact_target]
            evidence = [
                ans.identifier_confidence_reason
                or f"Contextual subquestion match '{exact_target}' supported by neighbouring answers."
            ]
            score, extra_ev = _score_child_overlap(ans, target_unit)
            evidence.extend(extra_ev)
            cand = MappingCandidate(
                answer_id=ans.answer_id,
                detected_label=det_lbl,
                normalized_label=norm_lbl,
                candidate_question_ids=[exact_target],
                selected_question_id=exact_target,
                mapping_method="contextual",
                supporting_evidence=evidence,
                confidence_indicator="high" if ans.visual_verification_used else "medium",
                requires_review=not ans.visual_verification_used,
                visual_verification_used=ans.visual_verification_used,
            )
            candidates.append(cand)
            assigned_answers_by_q[exact_target].append((ans, cand))
            answer_to_q[ans.answer_id] = exact_target
            strategy_counts["contextual"] += 1
            continue

        # Case 2B: Answer carries a multipart parent label (e.g., "Q5) The principle on" where Q5 has 5.a, 5.b)
        parent_key = None
        if norm_lbl in children_by_parent:
            parent_key = norm_lbl
        elif ans.detected_section_label and f"{ans.detected_section_label}.{norm_lbl}" in children_by_parent:
            parent_key = f"{ans.detected_section_label}.{norm_lbl}"
        elif norm_lbl in parent_by_id and parent_by_id[norm_lbl].subquestions:
            parent_key = norm_lbl

        restricted_candidates: list[QuestionUnit] = list(restricted_candidates_from_ambig)
        if not restricted_candidates and parent_key and parent_key in children_by_parent:
            siblings = children_by_parent[parent_key]
            restricted_candidates = list(siblings)
            scored = [(child, *_score_child_overlap(ans, child)) for child in siblings]
            scored.sort(key=lambda item: item[1], reverse=True)
            top_child, top_score, top_ev = scored[0]
            second_score = scored[1][1] if len(scored) > 1 else 0.0
            if top_score >= 2.5 and top_score > second_score + 0.5:
                cand = MappingCandidate(
                    answer_id=ans.answer_id,
                    detected_label=det_lbl,
                    normalized_label=norm_lbl,
                    candidate_question_ids=[c.canonical_question_id for c in siblings],
                    selected_question_id=top_child.canonical_question_id,
                    mapping_method="contextual",
                    supporting_evidence=[
                        f"Parent label Q{parent_key} disambiguated among children {[c.canonical_question_id for c in siblings]}."
                    ]
                    + top_ev,
                    confidence_indicator="high" if top_score >= 4.0 else "medium",
                    requires_review=False,
                    visual_verification_used=ans.visual_verification_used,
                )
                candidates.append(cand)
                assigned_answers_by_q[top_child.canonical_question_id].append((ans, cand))
                answer_to_q[ans.answer_id] = top_child.canonical_question_id
                strategy_counts["contextual"] += 1
                continue

        # Case 2C: Section-ambiguous bare ID (e.g. Section A Q1 vs Section B Q1) — narrow to matching bare IDs
        if not restricted_candidates and norm_lbl in bare_index and len(bare_index[norm_lbl]) > 1:
            restricted_candidates = [assessable_by_id[cid] for cid in bare_index[norm_lbl]]
            # Try neighbour section context!
            neighbour_sec = None
            if ans_idx > 0 and answers.answers[ans_idx - 1].answer_id in answer_to_q:
                prev_q = assessable_by_id[answer_to_q[answers.answers[ans_idx - 1].answer_id]]
                neighbour_sec = prev_q.section_id
            if neighbour_sec:
                sec_matches = [c for c in restricted_candidates if c.section_id == neighbour_sec]
                if len(sec_matches) == 1 and not assigned_answers_by_q[sec_matches[0].canonical_question_id]:
                    chosen = sec_matches[0]
                    cand = MappingCandidate(
                        answer_id=ans.answer_id,
                        detected_label=det_lbl,
                        normalized_label=norm_lbl,
                        candidate_question_ids=[c.canonical_question_id for c in restricted_candidates],
                        selected_question_id=chosen.canonical_question_id,
                        mapping_method="contextual",
                        supporting_evidence=[
                            f"Disambiguated repeated number '{norm_lbl}' using neighbouring section '{neighbour_sec}' -> Q{chosen.canonical_question_id}."
                        ],
                        confidence_indicator="medium",
                        visual_verification_used=ans.visual_verification_used,
                    )
                    candidates.append(cand)
                    assigned_answers_by_q[chosen.canonical_question_id].append((ans, cand))
                    answer_to_q[ans.answer_id] = chosen.canonical_question_id
                    strategy_counts["contextual"] += 1
                    continue

        # Build restricted candidate pool for Level 3 / Level 4 if not already narrowed
        if not restricted_candidates:
            # Prefer currently unassigned assessable units
            unassigned = [
                u for u in questions.assessable_units if not assigned_answers_by_q[u.canonical_question_id]
            ]
            restricted_candidates = unassigned if unassigned else list(questions.assessable_units)

        allowed_ids = [c.canonical_question_id for c in restricted_candidates]
        ans_payload = {
            "answer_id": ans.answer_id,
            "detected_question_label": det_lbl,
            "normalized_question_label": norm_lbl,
            "detected_parent_label": ans.detected_parent_label,
            "answer_text_final": ans.answer_text_final or ans.answer_text_normalized,
            "answer_state": ans.answer_state,
            "page_numbers": ans.answer_page_numbers,
        }
        cand_payload = [
            {
                "canonical_question_id": c.canonical_question_id,
                "original_question_label": c.original_question_label,
                "parent_question_id": c.parent_question_id,
                "shared_context": c.shared_context,
                "question_text": c.question_text_verified or c.question_text_raw,
                "options": [f"{o.label}) {o.text_verified or o.text_raw}" for o in c.options],
            }
            for c in restricted_candidates[:12]
        ]

        # ---------------------------------------------------------------
        # LEVEL 3: Restricted LLM semantic candidate resolution
        # ---------------------------------------------------------------
        selected_id: str | None = None
        method: MappingMethod = "unresolved"
        ev_list: list[str] = []
        conf_ind: ConfidenceIndicator = "uncertain"
        amb_reason = ""
        req_review = True
        vis_used = ans.visual_verification_used

        if verifier is not None and verifier.enabled and cand_payload:
            llm_res, llm_err = verifier.resolve_mapping_candidates_llm(
                answer_summary=ans_payload,
                candidate_questions=cand_payload,
                page_image_path=None,
            )
            if llm_res and not llm_err:
                raw_sel = llm_res.get("selected_question_id")
                sel_str = str(raw_sel).strip() if raw_sel not in (None, "", "UNRESOLVED") else None
                # Application-code invariant: strictly reject hallucinated IDs outside allowed_ids!
                if sel_str is not None and sel_str not in allowed_ids:
                    mapping_warnings.append(
                        f"Level 3 LLM returned unauthorized question_id '{sel_str}' for {ans.answer_id}; rejected."
                    )
                    sel_str = None
                    amb_reason = "LLM proposed an invalid question ID outside the verified candidate set."
                elif sel_str is not None:
                    selected_id = sel_str
                    method = "semantic_llm"
                    ev_list = [str(e) for e in (llm_res.get("supporting_evidence") or []) if str(e).strip()]
                    raw_conf = str(llm_res.get("confidence_indicator") or "medium").lower()
                    conf_ind = raw_conf if raw_conf in {"high", "medium", "low", "uncertain"} else "medium"  # type: ignore[assignment]
                    amb_reason = str(llm_res.get("ambiguity_reason") or "").strip()
                    req_review = bool(llm_res.get("requires_review", conf_ind in {"low", "uncertain"}))
            elif llm_err:
                amb_reason = f"Semantic resolution unavailable: {llm_err}"

        # ---------------------------------------------------------------
        # LEVEL 4: Targeted visual resolution (when still unresolved & page image exists)
        # ---------------------------------------------------------------
        if selected_id is None and verifier is not None and verifier.enabled and answer_page_renders:
            page_num = ans.answer_page_numbers[0] if ans.answer_page_numbers else None
            page_img = answer_page_renders.get(page_num) if page_num is not None else None
            if page_img and page_img.is_file() and cand_payload:
                vis_res, vis_err = verifier.resolve_mapping_candidates_llm(
                    answer_summary=ans_payload,
                    candidate_questions=cand_payload,
                    page_image_path=page_img,
                )
                if vis_res and not vis_err:
                    vis_used = True
                    raw_sel = vis_res.get("selected_question_id")
                    sel_str = str(raw_sel).strip() if raw_sel not in (None, "", "UNRESOLVED") else None
                    if sel_str is not None and sel_str in allowed_ids:
                        selected_id = sel_str
                        method = "visual_resolution"
                        ev_list = [str(e) for e in (vis_res.get("supporting_evidence") or []) if str(e).strip()]
                        raw_conf = str(vis_res.get("confidence_indicator") or "medium").lower()
                        conf_ind = raw_conf if raw_conf in {"high", "medium", "low", "uncertain"} else "medium"  # type: ignore[assignment]
                        amb_reason = str(vis_res.get("ambiguity_reason") or "").strip()
                        req_review = bool(vis_res.get("requires_review", False))
                    elif sel_str is not None:
                        mapping_warnings.append(
                            f"Level 4 visual resolver returned unauthorized question_id '{sel_str}' for {ans.answer_id}; rejected."
                        )

        # Deterministic lexical tiebreaker ONLY when offline (no verifier) and unambiguous strong match exists
        if selected_id is None and (verifier is None or not verifier.enabled) and not norm_lbl and restricted_candidates:
            scored = [(c, *_score_child_overlap(ans, c)) for c in restricted_candidates]
            scored.sort(key=lambda item: item[1], reverse=True)
            if scored and scored[0][1] >= 4.5 and (len(scored) == 1 or scored[0][1] > scored[1][1] + 2.0):
                selected_id = scored[0][0].canonical_question_id
                method = "contextual"
                ev_list = scored[0][2]
                conf_ind = "medium"
                req_review = True

        cand = MappingCandidate(
            answer_id=ans.answer_id,
            detected_label=det_lbl,
            normalized_label=norm_lbl,
            candidate_question_ids=allowed_ids,
            selected_question_id=selected_id,
            mapping_method=method,
            supporting_evidence=ev_list,
            confidence_indicator=conf_ind,
            ambiguity_reason=amb_reason or ("" if selected_id else "Could not uniquely associate answer block to a question unit."),
            requires_review=req_review,
            visual_verification_used=vis_used,
        )
        candidates.append(cand)
        if selected_id is not None:
            assigned_answers_by_q[selected_id].append((ans, cand))
            answer_to_q[ans.answer_id] = selected_id
            strategy_counts[method] = strategy_counts.get(method, 0) + 1
        else:
            unmapped_answers.append(ans.answer_id)
            strategy_counts["unresolved"] += 1

    # Assemble immutable MappedQuestionUnit records (one per assessable QuestionUnit)
    has_unresolved_blocks = len(unmapped_answers) > 0
    mapped_units: list[MappedQuestionUnit] = []
    for unit in questions.assessable_units:
        pairs = assigned_answers_by_q.get(unit.canonical_question_id) or []
        if not pairs:
            if unit.is_optional:
                presence_state = "unattempted_optional"
                unans_conf: ConfidenceIndicator = "high"
                unans_review = unit.requires_visual_verification
                unans_reasons = list(unit.uncertainty_reasons)
            elif has_unresolved_blocks:
                # CRITICAL V4.2 RULE: NEVER claim high-confidence verified_unanswered while unmapped answer blocks exist!
                presence_state = "absence_unverified"
                unans_conf = "low"
                unans_review = True
                unans_reasons = list(
                    dict.fromkeys(
                        list(unit.uncertainty_reasons)
                        + [
                            f"Absence not verified: {len(unmapped_answers)} student answer block(s) remain unmapped ({', '.join(unmapped_answers[:4])})."
                        ]
                    )
                )
            else:
                presence_state = "verified_unanswered"
                unans_conf = "high"
                unans_review = unit.requires_visual_verification
                unans_reasons = list(unit.uncertainty_reasons)

            mapped_units.append(
                MappedQuestionUnit(
                    question_id=unit.question_id,
                    canonical_question_id=unit.canonical_question_id,
                    original_question_label=unit.original_question_label,
                    parent_question_id=unit.parent_question_id,
                    section_id=unit.section_id,
                    question_type=unit.question_type,
                    question_text_raw=unit.question_text_raw,
                    question_text_verified=unit.question_text_verified,
                    shared_context=unit.shared_context,
                    options=list(unit.options),
                    max_marks=unit.max_marks,
                    parent_max_marks=unit.parent_max_marks,
                    marks_allocation_status=unit.marks_allocation_status,
                    topics=list(unit.topics),
                    answer_ids=[],
                    answer_state="not_answered",
                    answer_presence_state=presence_state,
                    question_page_numbers=list(unit.page_numbers),
                    question_line_ids=list(unit.source_line_ids),
                    question_source_regions=list(unit.question_source_regions),
                    question_image_assets=list(unit.image_assets),
                    mapping_method="unanswered",
                    mapping_evidence=[
                        "No matching answer block found in extracted answer inventory."
                        if not has_unresolved_blocks
                        else f"No answer mapped; absence unverified due to {len(unmapped_answers)} unresolved answer block(s)."
                    ],
                    confidence_indicator=unans_conf,
                    visual_verification_used=unit.visual_verification_used,
                    requires_review=unans_review,
                    uncertainty_reasons=unans_reasons,
                )
            )
            continue

        ans_blocks = [p[0] for p in pairs]
        cands = [p[1] for p in pairs]

        # Determine aggregate answer_state without conflating crossed_out with not_answered
        states = [a.answer_state for a in ans_blocks]
        if all(s == "crossed_out" for s in states):
            agg_state: AnswerStateV4 = "crossed_out"
        elif any(s == "answered" for s in states):
            agg_state = "answered"
        elif any(s == "partially_answered" for s in states):
            agg_state = "partially_answered"
        elif any(s == "diagram_only" for s in states):
            agg_state = "diagram_only"
        elif any(s == "unreadable" for s in states):
            agg_state = "unreadable"
        else:
            agg_state = "uncertain"

        raw_joined = "\n\n".join(a.answer_text_raw for a in ans_blocks if a.answer_text_raw.strip())
        norm_joined = "\n\n".join(a.answer_text_normalized for a in ans_blocks if a.answer_text_normalized.strip())
        vis_joined = "\n\n".join(a.visual_transcription for a in ans_blocks if a.visual_transcription.strip())
        final_joined = "\n\n".join(
            (a.visual_transcription or a.answer_text_final or a.answer_text_normalized)
            for a in ans_blocks
            if (a.visual_transcription or a.answer_text_final or a.answer_text_normalized).strip()
        )

        # If crossed_out with no active replacement, preserve crossed_out_content clearly
        crossed_out_all = list(dict.fromkeys(co for a in ans_blocks for co in a.crossed_out_content))
        if agg_state == "crossed_out" and not crossed_out_all and norm_joined:
            crossed_out_all = [norm_joined]

        answer_imgs = list(dict.fromkeys(im for a in ans_blocks for im in a.image_assets))
        answer_pages = sorted({p for a in ans_blocks for p in a.answer_page_numbers})
        answer_lines = list(dict.fromkeys(lid for a in ans_blocks for lid in a.source_line_ids))
        answer_regions = [r for a in ans_blocks for r in a.source_regions]
        corrections_all = [c for a in ans_blocks for c in a.corrections]
        teacher_ann_all = [t for a in ans_blocks for t in a.teacher_annotations]
        math_all = list(dict.fromkeys(m for a in ans_blocks for m in a.math_expressions))
        uncert_all = list(
            dict.fromkeys(
                list(unit.uncertainty_reasons)
                + [u for a in ans_blocks for u in a.uncertain_observations]
                + [c.ambiguity_reason for c in cands if c.ambiguity_reason]
            )
        )

        primary_cand = cands[0]
        if agg_state == "crossed_out":
            mapped_presence = "crossed_out"
        elif agg_state == "unreadable":
            mapped_presence = "unreadable"
        elif any(a.visual_verification_used for a in ans_blocks):
            mapped_presence = "answered_verified"
        else:
            mapped_presence = "answered_unverified"

        mapped_units.append(
            MappedQuestionUnit(
                question_id=unit.question_id,
                canonical_question_id=unit.canonical_question_id,
                original_question_label=unit.original_question_label,
                parent_question_id=unit.parent_question_id,
                section_id=unit.section_id,
                question_type=unit.question_type,
                question_text_raw=unit.question_text_raw,
                question_text_verified=unit.question_text_verified,
                shared_context=unit.shared_context,
                options=list(unit.options),
                max_marks=unit.max_marks,
                parent_max_marks=unit.parent_max_marks,
                marks_allocation_status=unit.marks_allocation_status,
                topics=list(unit.topics),
                answer_ids=[a.answer_id for a in ans_blocks],
                answer_state=agg_state,
                answer_presence_state=mapped_presence,
                answer_text_raw=raw_joined,
                answer_text_normalized=norm_joined,
                visual_transcription=vis_joined,
                answer_text_final=final_joined,
                crossed_out_content=crossed_out_all,
                corrections=corrections_all,
                teacher_annotations=teacher_ann_all,
                math_expressions=math_all,
                question_page_numbers=list(unit.page_numbers),
                answer_page_numbers=answer_pages,
                question_line_ids=list(unit.source_line_ids),
                answer_line_ids=answer_lines,
                question_source_regions=list(unit.question_source_regions),
                answer_source_regions=answer_regions,
                question_image_assets=list(unit.image_assets),
                answer_image_assets=answer_imgs,
                mapping_method=primary_cand.mapping_method,
                mapping_evidence=[e for c in cands for e in c.supporting_evidence],
                confidence_indicator=primary_cand.confidence_indicator,
                visual_verification_used=bool(
                    unit.visual_verification_used
                    or any(a.visual_verification_used for a in ans_blocks)
                    or any(c.visual_verification_used for c in cands)
                ),
                requires_review=bool(
                    unit.requires_visual_verification
                    or any(c.requires_review for c in cands)
                    or agg_state in {"unreadable", "uncertain"}
                ),
                uncertainty_reasons=uncert_all,
            )
        )

    # Post-check immutability invariant
    if questions.compute_immutable_hash() != actual_hash:
        raise RuntimeError("Stage A3 violated QuestionInventoryV4 immutability invariant.")

    layout_mode = "answers_separate" if input_mode == "separate" else "same_page_mixed"
    return MappingResultV4(
        mapping_version=mapping_version,
        question_inventory_version=questions.version,
        question_inventory_hash=expected_hash,
        answer_inventory_version=answers.version,
        input_mode="separate" if input_mode == "separate" else "combined",
        layout={
            "mode": layout_mode,
            "notes": (
                f"Hybrid 4-level mapping (exact_id={strategy_counts['exact_id']}, "
                f"contextual={strategy_counts['contextual']}, "
                f"semantic_llm={strategy_counts['semantic_llm']}, "
                f"visual_resolution={strategy_counts['visual_resolution']}, "
                f"unresolved={strategy_counts['unresolved']})"
            ),
        },
        mapped_units=mapped_units,
        candidates=candidates,
        unmapped_answers=unmapped_answers,
        merged_continuations=merged_continuations,
        discarded_non_answer_blocks=[nb.block_id for nb in answers.non_answer_blocks],
        strategy_summary=strategy_counts,
        mapping_warnings=mapping_warnings,
    )
