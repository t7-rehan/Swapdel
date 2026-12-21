"""Business rules engine for department routing, priority, and human review."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config.settings import (
    DEPARTMENT_MAP,
    HIGH_URGENCY_KEYWORDS,
    MEDIUM_URGENCY_KEYWORDS,
    REVIEW_MARGIN_THRESHOLD,
    REVIEW_SCORE_THRESHOLD,
    UNCERTAIN_CATEGORY,
)


@dataclass(frozen=True)
class BusinessRulesResult:
    """Structured output from the business rules engine."""

    department: str
    priority: str
    priority_reason: str
    human_review_status: str
    review_reason: str


def assign_department(
    category: str, department_map: Optional[Dict[str, str]] = None
) -> str:
    """Map a predicted ticket category to its support department."""
    mapping = department_map or DEPARTMENT_MAP
    return mapping.get(category, "General Support")


def assign_priority(
    message: str, category: str, category_score: float
) -> Tuple[str, str]:
    """Assign High/Medium/Low priority from urgency indicators and issue context.

    Negative sentiment alone never automatically assigns High priority.
    """
    lowered = message.lower()
    for kw in HIGH_URGENCY_KEYWORDS:
        if kw in lowered:
            return "High", f"Urgency indicator detected: '{kw}'"

    if category in ("Technical Issue", "Billing/Payment", "Account/Login") and category_score >= 0.70:
        return "Medium", f"Core operational category ({category}) with model score {category_score:.2f}"

    for kw in MEDIUM_URGENCY_KEYWORDS:
        if kw in lowered:
            return "Medium", f"Issue context indicator detected: '{kw}'"

    if category in ("Delivery/Shipping", "Refund/Return"):
        return "Medium", f"Standard fulfillment/return category ({category})"

    return "Low", "No high/medium urgency indicators detected"


def evaluate_human_review(
    ranked_scores: List[Tuple[str, float]],
    predicted_category: Optional[str] = None,
    score_threshold: float = REVIEW_SCORE_THRESHOLD,
    margin_threshold: float = REVIEW_MARGIN_THRESHOLD,
) -> Tuple[str, str]:
    """Flag uncertain classifications for human review using uncalibrated model scores."""
    if not ranked_scores:
        return "NEEDS_REVIEW", "No classification scores returned"

    top_cat, top_score = ranked_scores[0]
    effective_cat = predicted_category or top_cat
    if effective_cat == UNCERTAIN_CATEGORY:
        return (
            "NEEDS_REVIEW",
            f"Predicted {UNCERTAIN_CATEGORY} (top model score {top_score:.2f}); manual triage required",
        )

    if top_score < score_threshold:
        return (
            "NEEDS_REVIEW",
            f"Top model score ({top_score:.2f}) below threshold ({score_threshold:.2f}) for {top_cat}",
        )

    if len(ranked_scores) > 1:
        second_cat, second_score = ranked_scores[1]
        margin = top_score - second_score
        if margin < margin_threshold:
            return (
                "NEEDS_REVIEW",
                f"Narrow score margin ({margin:.2f} < {margin_threshold:.2f}) between {top_cat} and {second_cat}",
            )

    return "AUTO_APPROVED", "Classification score and margin above review thresholds"


def evaluate_business_rules(
    message: str,
    ranked_scores: List[Tuple[str, float]],
    sentiment: str,
    sentiment_score: float,
    predicted_category: Optional[str] = None,
) -> BusinessRulesResult:
    """Combine department mapping, priority assignment, and human-review evaluation."""
    _ = (sentiment, sentiment_score)
    top_category = predicted_category or (ranked_scores[0][0] if ranked_scores else "General Inquiry")
    top_score = ranked_scores[0][1] if ranked_scores else 0.0

    department = assign_department(top_category)
    priority, priority_reason = assign_priority(message, top_category, top_score)
    review_status, review_reason = evaluate_human_review(
        ranked_scores, predicted_category=top_category
    )

    return BusinessRulesResult(
        department=department,
        priority=priority,
        priority_reason=priority_reason,
        human_review_status=review_status,
        review_reason=review_reason,
    )
