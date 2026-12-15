"""Unit tests for the business rules engine."""

from src.rules.engine import check_human_review, compute_priority, evaluate_rules, map_department


def test_department_mapping():
    assert map_department("Billing/Payment") == "Finance"
    assert map_department("Delivery/Shipping") == "Logistics"
    assert map_department("Technical Issue") == "Technical Support"
    assert map_department("Refund/Return") == "Returns Team"
    assert map_department("Account/Login") == "Account Support"
    assert map_department("General Inquiry") == "General Support"
    assert map_department("Unknown") == "General Support"


def test_negative_sentiment_does_not_auto_escalate_priority():
    decision = evaluate_rules(
        message="I am unhappy with how long the general FAQ took to load.",
        ranked_scores=[("General Inquiry", 0.85), ("Technical Issue", 0.10)],
        sentiment_label="NEGATIVE",
        sentiment_score=0.99,
    )
    assert decision.priority == "Low"
    assert decision.department == "General Support"
    assert decision.needs_human_review is False


def test_urgent_keyword_sets_urgent_priority():
    assert compute_priority("I was charged twice on my card!", "Billing/Payment", 0.8) == "Urgent"


def test_human_review_flags_low_confidence_and_narrow_margin():
    low_conf, reason1 = check_human_review([("Technical Issue", 0.35), ("General Inquiry", 0.20)])
    assert low_conf is True
    assert "Low confidence" in reason1

    narrow, reason2 = check_human_review([("Technical Issue", 0.52), ("Account/Login", 0.48)])
    assert narrow is True
    assert "Narrow margin" in reason2
