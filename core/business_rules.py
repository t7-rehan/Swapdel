"""Business rules engine for department routing, SLA urgency analysis, and human review."""

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple

from config.settings import (
    DEPARTMENT_MAP,
    PRIORITY_ORDER,
    REVIEW_MARGIN_THRESHOLD,
    REVIEW_SCORE_THRESHOLD,
    UNCERTAIN_CATEGORY,
    URGENCY_SIGNAL_RULES,
)


@dataclass(frozen=True)
class UrgencyAssessment:
    """Structured urgency assessment separating deterministic rules from ML predictions."""

    priority: str
    reason: str
    urgency_signals: Tuple[str, ...]
    evidence: Tuple[str, ...]
    basis: str
    confidence_note: str
    priority_review_required: bool
    priority_review_reason: str


@dataclass(frozen=True)
class BusinessRulesResult:
    """Structured output from the business rules engine."""

    department: str
    priority: str
    priority_reason: str
    human_review_status: str
    review_reason: str
    urgency_signals: Tuple[str, ...] = ()
    urgency_evidence: Tuple[str, ...] = ()
    priority_basis: str = "Deterministic Business Rule"
    priority_confidence_note: str = ""
    priority_review_required: bool = False
    priority_review_reason: str = ""


def assign_department(
    category: str, department_map: Optional[Dict[str, str]] = None
) -> str:
    """Map a predicted ticket category to its support department."""
    mapping = department_map or DEPARTMENT_MAP
    return mapping.get(category, "General Support")


def _extract_urgency_hits(
    message: str,
    urgency_rules: Tuple[Dict[str, object], ...] = URGENCY_SIGNAL_RULES,
) -> List[Tuple[str, str, str]]:
    """Return ordered (dimension, severity, verbatim_evidence) matches without duplicates."""
    hits: List[Tuple[str, str, str]] = []
    seen_evidence: set[str] = set()
    for rule in urgency_rules:
        dimension = str(rule["dimension"])
        severity = str(rule["severity"])
        for pattern in rule["patterns"]:
            regex = re.compile(
                r"(?<!\w)" + re.escape(str(pattern)) + r"(?!\w)",
                flags=re.IGNORECASE,
            )
            match = regex.search(message)
            if not match:
                continue
            snippet = match.group(0)
            key = f"{dimension}:{snippet.lower()}"
            if key not in seen_evidence:
                seen_evidence.add(key)
                hits.append((dimension, severity, snippet))
    hits.sort(key=lambda item: PRIORITY_ORDER.get(item[1], 0), reverse=True)
    return hits


def assess_urgency(
    message: str,
    category: str,
    category_score: float,
    human_review_status: str = "AUTO_APPROVED",
    urgency_rules: Tuple[Dict[str, object], ...] = URGENCY_SIGNAL_RULES,
) -> UrgencyAssessment:
    """Evaluate urgency across issue/impact dimensions; sentiment alone never sets priority."""
    hits = _extract_urgency_hits(message, urgency_rules=urgency_rules)
    dimensions: List[str] = []
    evidence: List[str] = []
    high_dims: set[str] = set()
    crit_dims: List[str] = []

    for dim, sev, snippet in hits:
        if dim not in dimensions:
            dimensions.append(dim)
        if snippet not in evidence:
            evidence.append(snippet)
        if sev == "Critical":
            crit_dims.append(dim)
        elif sev == "High":
            high_dims.add(dim)

    ev_preview = ", ".join(f"'{e}'" for e in evidence[:3])
    dim_preview = ", ".join(dimensions[:3])

    if crit_dims:
        priority = "Critical"
        reason = f"Critical urgency signal ({dim_preview}) extracted from message: {ev_preview}"
        basis = "Deterministic Urgency Rule (Sentiment Independent)"
        conf_note = (
            f"Rule-based match across {len(dimensions)} urgency dimension(s); "
            "independent of sentiment model"
        )
    elif len(high_dims) >= 2:
        priority = "Critical"
        reason = (
            f"Compounded high urgency across {len(high_dims)} dimensions "
            f"({dim_preview}): {ev_preview}"
        )
        basis = "Deterministic Compound Rule (Sentiment Independent)"
        conf_note = (
            f"Escalated by {len(high_dims)} concurrent High urgency dimensions; "
            "independent of sentiment model"
        )
    elif high_dims:
        priority = "High"
        reason = f"High urgency signal ({dim_preview}) extracted from message: {ev_preview}"
        basis = "Deterministic Urgency Rule (Sentiment Independent)"
        conf_note = (
            f"Rule-based match on {dim_preview}; independent of sentiment model"
        )
    elif hits:
        priority = "Medium"
        reason = f"Operational issue indicator ({dim_preview}) extracted: {ev_preview}"
        basis = "Deterministic Context Rule (Sentiment Independent)"
        conf_note = (
            f"Rule-based match on {dim_preview}; independent of sentiment model"
        )
    elif (
        category in ("Technical Issue", "Billing/Payment", "Account/Login")
        and category_score >= 0.70
    ):
        priority = "Medium"
        reason = (
            f"Core operational category ({category}) with uncalibrated classifier "
            f"score {category_score:.2f}"
        )
        basis = "Hybrid (Category Model Score + Context Rule)"
        conf_note = (
            f"Derived from category model score {category_score:.2f} (uncalibrated) "
            "+ deterministic category policy; sentiment ignored"
        )
    elif category in ("Delivery/Shipping", "Refund/Return"):
        priority = "Medium"
        reason = f"Standard fulfillment/return workflow category ({category})"
        basis = "Hybrid (Category Prediction + Context Rule)"
        conf_note = (
            f"Derived from predicted category ({category}, score {category_score:.2f}); "
            "sentiment ignored"
        )
    else:
        priority = "Low"
        reason = (
            "No urgency or operational impact indicators detected; negative sentiment "
            "alone does not elevate priority"
        )
        basis = "Deterministic Fallback Rule (Sentiment Independent)"
        conf_note = "No urgency rules matched; sentiment model excluded from priority decision"

    if priority == "Critical":
        p_rev_req = True
        p_rev_reason = "Critical priority (1h SLA target) requires immediate human verification & escalation review"
    elif human_review_status == "NEEDS_REVIEW":
        p_rev_req = True
        p_rev_reason = "Uncertain AI categorization requires human verification of SLA priority"
    elif dimensions == ["Explicit customer urgency"]:
        p_rev_req = True
        p_rev_reason = (
            "Explicit urgency stated without specific operational consequence/failure evidence; "
            "confirm priority"
        )
    else:
        p_rev_req = False
        p_rev_reason = "Priority supported by deterministic rule criteria without review conflict"

    return UrgencyAssessment(
        priority=priority,
        reason=reason,
        urgency_signals=tuple(dimensions),
        evidence=tuple(evidence),
        basis=basis,
        confidence_note=conf_note,
        priority_review_required=p_rev_req,
        priority_review_reason=p_rev_reason,
    )


def assign_priority(
    message: str, category: str, category_score: float
) -> Tuple[str, str]:
    """Assign Critical/High/Medium/Low priority from urgency indicators and issue context.

    Negative sentiment alone never automatically elevates priority.
    """
    assessment = assess_urgency(message=message, category=category, category_score=category_score)
    return assessment.priority, assessment.reason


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
    """Combine department mapping, SLA urgency assessment, and human-review evaluation."""
    _ = (sentiment, sentiment_score)
    top_category = predicted_category or (ranked_scores[0][0] if ranked_scores else "General Inquiry")
    top_score = ranked_scores[0][1] if ranked_scores else 0.0

    department = assign_department(top_category)
    review_status, review_reason = evaluate_human_review(
        ranked_scores, predicted_category=top_category
    )
    urgency = assess_urgency(
        message=message,
        category=top_category,
        category_score=top_score,
        human_review_status=review_status,
    )

    return BusinessRulesResult(
        department=department,
        priority=urgency.priority,
        priority_reason=urgency.reason,
        human_review_status=review_status,
        review_reason=review_reason,
        urgency_signals=urgency.urgency_signals,
        urgency_evidence=urgency.evidence,
        priority_basis=urgency.basis,
        priority_confidence_note=urgency.confidence_note,
        priority_review_required=urgency.priority_review_required,
        priority_review_reason=urgency.priority_review_reason,
    )
