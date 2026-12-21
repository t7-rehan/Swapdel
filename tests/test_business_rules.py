"""Unit tests for business rules: department, priority, and review thresholds."""

from core.business_rules import (
    assign_department,
    assign_priority,
    evaluate_business_rules,
    evaluate_human_review,
)


def test_department_assignment():
    assert assign_department("Billing/Payment") == "Finance"
    assert assign_department("Delivery/Shipping") == "Logistics"
    assert assign_department("Technical Issue") == "Technical Support"
    assert assign_department("Refund/Return") == "Returns Team"
    assert assign_department("Account/Login") == "Account Support"
    assert assign_department("General Inquiry") == "General Support"


def test_negative_sentiment_never_auto_assigns_high_priority():
    res = evaluate_business_rules(
        message="I am frustrated that the general help page is a bit wordy.",
        ranked_scores=[("General Inquiry", 0.88), ("Technical Issue", 0.12)],
        sentiment="NEGATIVE",
        sentiment_score=0.99,
    )
    assert res.suggested_priority == "Low" if hasattr(res, "suggested_priority") else res.priority == "Low"
    assert res.priority == "Low"
    assert res.department == "General Support"


def test_urgency_indicator_assigns_high_priority():
    priority, reason = assign_priority("My account was charged twice!", "Billing/Payment", 0.85)
    assert priority == "High"
    assert "charged twice" in reason


def test_confidence_thresholds_flag_human_review():
    status1, _ = evaluate_human_review([("Technical Issue", 0.30), ("General Inquiry", 0.20)])
    assert status1 == "NEEDS_REVIEW"

    status2, _ = evaluate_human_review([("Technical Issue", 0.55), ("Account/Login", 0.50)])
    assert status2 == "NEEDS_REVIEW"

    status3, _ = evaluate_human_review([("Technical Issue", 0.85), ("Account/Login", 0.15)])
    assert status3 == "AUTO_APPROVED"

    status4, reason4 = evaluate_human_review(
        [("Billing/Payment", 0.25), ("General Inquiry", 0.20)],
        predicted_category="Other/Uncertain",
    )
    assert status4 == "NEEDS_REVIEW"
    assert "Other/Uncertain" in reason4


def test_other_uncertain_maps_to_general_support_and_review():
    res = evaluate_business_rules(
        message="Just testing if anyone is around today.",
        ranked_scores=[("General Inquiry", 0.28), ("Technical Issue", 0.22)],
        sentiment="NEUTRAL",
        sentiment_score=0.80,
        predicted_category="Other/Uncertain",
    )
    assert res.department == "General Support"
    assert res.human_review_status == "NEEDS_REVIEW"
