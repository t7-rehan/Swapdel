"""Model-native AI explainability and human-review decision transparency for Swapdel."""

import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    CLASSIFICATION_HYPOTHESIS_TEMPLATE,
    DEFAULT_ROUTING_STRATEGY,
    MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD,
    REVIEW_MARGIN_THRESHOLD,
    REVIEW_SCORE_THRESHOLD,
    UNCERTAIN_CATEGORY,
    UNCERTAIN_SCORE_THRESHOLD,
)

MAX_EXPLAINABILITY_SEGMENTS = 6
MIN_SUPPORT_SCORE_DROP = 0.01


def segment_text_for_occlusion(
    text: str, max_segments: int = MAX_EXPLAINABILITY_SEGMENTS
) -> List[Dict[str, Any]]:
    """Split text into ordered non-overlapping spans for model-native leave-one-out ablation."""
    cleaned = text.strip()
    if not cleaned:
        return []

    clause_matches = [
        m
        for m in re.finditer(r"[^.!?;,\n]+", cleaned)
        if m.group(0).strip()
    ]
    if len(clause_matches) >= 2:
        # Merge adjacent tiny fragments if there are more clauses than max_segments
        spans = [
            {"start": m.start(), "end": m.end(), "text": m.group(0).strip()}
            for m in clause_matches
        ]
        while len(spans) > max_segments:
            # Merge the shortest span with its shorter neighbor
            idx = min(range(len(spans)), key=lambda i: len(spans[i]["text"]))
            merge_with = (
                idx + 1
                if idx == 0
                else (
                    idx - 1
                    if idx == len(spans) - 1
                    else (
                        idx - 1
                        if len(spans[idx - 1]["text"]) <= len(spans[idx + 1]["text"])
                        else idx + 1
                    )
                )
            )
            lo, hi = min(idx, merge_with), max(idx, merge_with)
            merged_start = spans[lo]["start"]
            merged_end = spans[hi]["end"]
            spans[lo : hi + 1] = [
                {
                    "start": merged_start,
                    "end": merged_end,
                    "text": cleaned[merged_start:merged_end].strip(),
                }
            ]
        return spans

    tokens = list(re.finditer(r"\S+", cleaned))
    if len(tokens) < 2:
        return []

    bucket_count = min(max_segments, len(tokens))
    chunk_size = math.ceil(len(tokens) / bucket_count)
    word_spans: List[Dict[str, Any]] = []
    for i in range(0, len(tokens), chunk_size):
        group = tokens[i : i + chunk_size]
        s_idx = group[0].start()
        e_idx = group[-1].end()
        word_spans.append(
            {"start": s_idx, "end": e_idx, "text": cleaned[s_idx:e_idx]}
        )
    return word_spans


def build_human_review_explanation(
    predicted_category: str,
    all_scores: List[Tuple[str, float]],
    human_review_status: str,
    review_reason: str,
    priority: str,
    priority_review_required: bool,
    priority_review_reason: str,
    uncertain_score_threshold: float,
    review_score_threshold: float = REVIEW_SCORE_THRESHOLD,
    review_margin_threshold: float = REVIEW_MARGIN_THRESHOLD,
) -> Dict[str, Any]:
    """Explain human-review decisions strictly from actual scores, margins, and configured gates."""
    top_cat, top_score = all_scores[0] if all_scores else (predicted_category, 0.0)
    second_cat, second_score = (
        all_scores[1] if len(all_scores) > 1 else ("None", 0.0)
    )
    margin = round(float(top_score) - float(second_score), 4) if len(all_scores) > 1 else round(float(top_score), 4)

    uncertain_triggered = predicted_category == UNCERTAIN_CATEGORY
    low_score_triggered = float(top_score) < float(review_score_threshold)
    narrow_margin_triggered = (
        len(all_scores) > 1 and margin < float(review_margin_threshold)
    )

    checks: List[Dict[str, Any]] = [
        {
            "rule": "Uncertain Fallback Gate",
            "status": "Flagged" if uncertain_triggered else "Passed",
            "detail": (
                f"Top hypothesis '{top_cat}' scored {top_score:.3f} vs uncertain threshold "
                f"{uncertain_score_threshold:.2f} -> assigned '{predicted_category}'."
            ),
        },
        {
            "rule": "Minimum Score Threshold",
            "status": "Flagged" if low_score_triggered else "Passed",
            "detail": (
                f"Top uncalibrated score {top_score:.3f} vs review threshold "
                f"{review_score_threshold:.2f}."
            ),
        },
        {
            "rule": "Top-2 Disambiguation Margin",
            "status": "Flagged" if narrow_margin_triggered else "Passed",
            "detail": (
                f"Margin between '{top_cat}' ({top_score:.3f}) and '{second_cat}' "
                f"({second_score:.3f}) is {margin:.3f} vs minimum margin {review_margin_threshold:.2f}."
                if len(all_scores) > 1
                else "Only one candidate category evaluated."
            ),
        },
        {
            "rule": "SLA Priority & Escalation Check",
            "status": "Review Recommended" if priority_review_required else "Clear",
            "detail": (
                f"Priority '{priority}': "
                + (priority_review_reason or "Supported by deterministic urgency rules.")
            ),
        },
    ]

    return {
        "decision": human_review_status,
        "summary": review_reason,
        "priority_review_required": bool(priority_review_required),
        "priority_review_reason": priority_review_reason,
        "thresholds": {
            "uncertain_score_threshold": float(uncertain_score_threshold),
            "review_score_threshold": float(review_score_threshold),
            "review_margin_threshold": float(review_margin_threshold),
        },
        "measured": {
            "top_candidate": top_cat,
            "top_score": round(float(top_score), 4),
            "second_candidate": second_cat,
            "second_score": round(float(second_score), 4),
            "top2_margin": margin,
        },
        "checks": checks,
    }


def generate_classification_explanation(
    router: Any,
    message: str,
    predicted_category: str,
    category_model_score: float,
    alternative_categories: List[Dict[str, Any]],
    all_scores: List[Tuple[str, float]],
    sentiment: str,
    sentiment_model_score: float,
    sentiment_scores: Dict[str, float],
    human_review_status: str,
    review_reason: str,
    priority: str,
    priority_review_required: bool,
    priority_review_reason: str,
    classifier_model_id: str,
    language_code: str = "en",
    uncertain_score_threshold: Optional[float] = None,
    hypothesis_template: Optional[str] = None,
    routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    run_occlusion: bool = True,
) -> Dict[str, Any]:
    """Generate model-native leave-one-span-out occlusion and review decision explanation.

    Never fabricates explanations or substitutes keyword dictionaries as model reasoning.
    """
    eff_unc_thresh = (
        float(uncertain_score_threshold)
        if uncertain_score_threshold is not None
        else (
            MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD
            if language_code in ("hi", "mr")
            else UNCERTAIN_SCORE_THRESHOLD
        )
    )
    eff_template = hypothesis_template or CLASSIFICATION_HYPOTHESIS_TEMPLATE

    # When uncertain fallback fired, evaluate occlusion against the #1 NLI candidate hypothesis
    target_category = all_scores[0][0] if all_scores else predicted_category
    base_target_score = float(all_scores[0][1]) if all_scores else float(category_model_score)

    review_expl = build_human_review_explanation(
        predicted_category=predicted_category,
        all_scores=all_scores,
        human_review_status=human_review_status,
        review_reason=review_reason,
        priority=priority,
        priority_review_required=priority_review_required,
        priority_review_reason=priority_review_reason,
        uncertain_score_threshold=eff_unc_thresh,
    )

    confidence_payload = {
        "top_score": round(float(base_target_score), 4),
        "second_score": round(float(all_scores[1][1]), 4) if len(all_scores) > 1 else 0.0,
        "top2_margin": review_expl["measured"]["top2_margin"],
        "score_label": (
            "Uncalibrated NLI model score across candidate category hypotheses "
            "(not a calibrated probability)"
        ),
        "sentiment": {
            "label": sentiment,
            "model_score": round(float(sentiment_model_score), 4),
            "scores": {k: round(float(v), 4) for k, v in sentiment_scores.items()},
        },
    }

    supporting_spans: List[Dict[str, Any]] = []
    segment_attributions: List[Dict[str, Any]] = []
    attribution_time_ms = 0.0

    if not run_occlusion:
        attribution_status = "deferred"
        attribution_note = (
            "Model-native span occlusion was skipped during batch processing; "
            "run on-demand attribution in Ticket Queue."
        )
    else:
        spans = segment_text_for_occlusion(message, max_segments=MAX_EXPLAINABILITY_SEGMENTS)
        if len(spans) < 2:
            attribution_status = "skipped_single_span"
            attribution_note = (
                "Message contains a single indivisible segment; leave-one-span-out "
                "occlusion requires at least two text spans."
            )
        else:
            t0 = time.perf_counter()
            errors: List[str] = []
            for span in spans:
                ablated_raw = f"{message[:span['start']]} {message[span['end']:]}".strip()
                ablated_text = " ".join(ablated_raw.split())
                if not ablated_text:
                    continue
                try:
                    ablated_res = router.classify_ticket(
                        ablated_text,
                        language_code=language_code,
                        uncertain_threshold=eff_unc_thresh,
                        hypothesis_template=eff_template,
                        routing_strategy=routing_strategy,
                    )
                    ablated_map = dict(ablated_res["all_scores"])
                    ablated_score = float(ablated_map.get(target_category, 0.0))
                    score_drop = round(base_target_score - ablated_score, 4)
                    impact = (
                        "Supporting"
                        if score_drop >= MIN_SUPPORT_SCORE_DROP
                        else ("Counter-evidence" if score_drop <= -MIN_SUPPORT_SCORE_DROP else "Minimal")
                    )
                    entry = {
                        "text": span["text"],
                        "start": int(span["start"]),
                        "end": int(span["end"]),
                        "base_score": round(base_target_score, 4),
                        "ablated_score": round(ablated_score, 4),
                        "score_drop": score_drop,
                        "impact": impact,
                    }
                    segment_attributions.append(entry)
                    if score_drop >= MIN_SUPPORT_SCORE_DROP:
                        supporting_spans.append(entry)
                except Exception as exc:
                    errors.append(str(exc))

            attribution_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            supporting_spans.sort(key=lambda x: x["score_drop"], reverse=True)
            segment_attributions.sort(key=lambda x: x["score_drop"], reverse=True)

            if errors and not segment_attributions:
                attribution_status = "error"
                attribution_note = (
                    f"Model occlusion could not complete on '{classifier_model_id}': {errors[0]}"
                )
            elif supporting_spans:
                attribution_status = "completed"
                attribution_note = (
                    f"Measured via model-native leave-one-span-out occlusion across "
                    f"{len(segment_attributions)} span(s) using {classifier_model_id}. "
                    f"Score drop measures the decrease in the model's uncalibrated score for "
                    f"'{target_category}' when removing that span."
                )
            else:
                attribution_status = "no_single_span_drop"
                attribution_note = (
                    f"Model-native occlusion tested {len(segment_attributions)} span(s) using "
                    f"{classifier_model_id}; no single span removal lowered '{target_category}' "
                    f"by >= {MIN_SUPPORT_SCORE_DROP:.2f} (prediction relies on distributed phrasing)."
                )

    return {
        "method": "model-native-leave-one-span-out-occlusion",
        "model_id": classifier_model_id,
        "language_code": language_code,
        "predicted_category": predicted_category,
        "explained_candidate_category": target_category,
        "category_model_score": round(float(category_model_score), 4),
        "alternative_categories": [
            {
                "category": item["category"],
                "model_score": round(float(item["model_score"]), 4),
            }
            for item in alternative_categories
        ],
        "confidence": confidence_payload,
        "supporting_spans": supporting_spans,
        "all_span_attributions": segment_attributions,
        "attribution_status": attribution_status,
        "attribution_note": attribution_note,
        "attribution_time_ms": attribution_time_ms,
        "review_explanation": review_expl,
    }
