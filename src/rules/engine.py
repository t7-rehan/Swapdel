"""Business rules engine for department routing, priority, and human-review flags."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.config import (
    DEPARTMENT_MAP,
    REVIEW_CONFIDENCE_THRESHOLD,
    REVIEW_MARGIN_THRESHOLD,
    URGENT_KEYWORDS,
)


@dataclass(frozen=True)
class RulesDecision:
    """Result of applying business rules to model predictions."""

    department: str
    priority: str
    needs_human_review: bool
    review_reason: str


def map_department(category: str) -> str:
    """Map a ticket category to its responsible support department."""
    return DEPARTMENT_MAP.get(category, "General Support")


def compute_priority(message: str, category: str, confidence: float) -> str:
    """Compute ticket priority without equating negative sentiment to high priority."""
    lowered = message.lower()
    if any(kw in lowered for kw in URGENT_KEYWORDS):
        return "Urgent"
    if category in ("Technical Issue", "Billing/Payment", "Account/Login") and confidence >= 0.60:
        return "High"
    if category in ("Delivery/Shipping", "Refund/Return"):
        return "Medium"
    return "Low"


def check_human_review(ranked_scores: List[Tuple[str, float]]) -> Tuple[bool, str]:
    """Flag uncertain predictions based on top-1 confidence and top-2 margin."""
    if not ranked_scores:
        return True, "No classification scores available"

    top_label, top_score = ranked_scores[0]
    if top_score < REVIEW_CONFIDENCE_THRESHOLD:
        return True, f"Low confidence ({top_score:.2f} < {REVIEW_CONFIDENCE_THRESHOLD:.2f}) for {top_label}"

    if len(ranked_scores) > 1:
        second_label, second_score = ranked_scores[1]
        margin = top_score - second_score
        if margin < REVIEW_MARGIN_THRESHOLD:
            return True, f"Narrow margin ({margin:.2f}) between {top_label} and {second_label}"

    return False, ""


def evaluate_rules(
    message: str,
    ranked_scores: List[Tuple[str, float]],
    sentiment_label: str,
    sentiment_score: float,
) -> RulesDecision:
    """Apply department mapping, priority rules, and human-review checks."""
    # sentiment_label and sentiment_score are accepted for auditability,
    # but negative sentiment never automatically escalates priority.
    _ = (sentiment_label, sentiment_score)
    top_category = ranked_scores[0][0] if ranked_scores else "General Inquiry"
    top_confidence = ranked_scores[0][1] if ranked_scores else 0.0

    department = map_department(top_category)
    priority = compute_priority(message, top_category, top_confidence)
    needs_review, reason = check_human_review(ranked_scores)

    return RulesDecision(
        department=department,
        priority=priority,
        needs_human_review=needs_review,
        review_reason=reason,
    )
