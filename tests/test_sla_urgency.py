"""Unit and persistence tests for Phase 15 SLA & Urgency Intelligence."""

from datetime import datetime, timedelta, timezone

import pytest

from core.business_rules import assess_urgency, evaluate_business_rules
from core.model_router import ModelRouter
from core.sla import evaluate_ticket_sla, format_utc_timestamp
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _SLAFakeManager:
    """Fast deterministic mock for ticket creation and SLA pipeline tests."""

    def predict(self, key: str, *args, **kwargs):
        text = str(args[0]).lower()
        if key == "classification":
            if "outage" in text or "system is down" in text or "data loss" in text:
                scores = [
                    ("a software bug, crash, or technical system issue", 0.88),
                    ("account login, password recovery, or access permissions", 0.08),
                    ("a billing, payment, or invoice matter", 0.04),
                ]
            elif "hacked" in text or "unauthorized" in text or "locked out" in text:
                scores = [
                    ("account login, password recovery, or access permissions", 0.86),
                    ("a software bug, crash, or technical system issue", 0.09),
                    ("a billing, payment, or invoice matter", 0.05),
                ]
            elif "payment" in text or "charged" in text or "transaction" in text:
                scores = [
                    ("a billing, payment, or invoice matter", 0.87),
                    ("requesting a product return or monetary refund", 0.08),
                    ("asking a general question about company policy, pricing, or service options", 0.05),
                ]
            elif "package" in text or "delayed" in text:
                scores = [
                    ("a package delivery, shipping, or parcel tracking matter", 0.85),
                    ("asking a general question about company policy, pricing, or service options", 0.10),
                    ("a billing, payment, or invoice matter", 0.05),
                ]
            else:
                scores = [
                    ("asking a general question about company policy, pricing, or service options", 0.89),
                    ("a software bug, crash, or technical system issue", 0.06),
                    ("a billing, payment, or invoice matter", 0.05),
                ]
            return {
                "output": {
                    "labels": [s[0] for s in scores],
                    "scores": [s[1] for s in scores],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 1.0,
                "inference_time_ms": 1.0,
            }
        if key == "sentiment":
            return {
                "output": [{"label": "negative", "score": 0.99}],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "device": "cpu",
                "load_time_ms": 1.0,
                "inference_time_ms": 1.0,
            }
        if key == "embedding":
            return {
                "output": [1.0, 0.0, 0.0, 0.0],
                "model_id": "sentence-transformers/all-MiniLM-L6-v2",
                "device": "cpu",
                "load_time_ms": 1.0,
                "inference_time_ms": 1.0,
            }
        raise KeyError(key)


def test_negative_sentiment_without_urgency_never_becomes_high_or_critical():
    res = evaluate_business_rules(
        message="I am furious and disgusted with the layout of your documentation page!",
        ranked_scores=[("General Inquiry", 0.90), ("Technical Issue", 0.10)],
        sentiment="NEGATIVE",
        sentiment_score=0.99,
        predicted_category="General Inquiry",
    )
    assert res.priority == "Low"
    assert res.urgency_evidence == ()
    assert "sentiment" in res.priority_basis.lower()


@pytest.mark.parametrize(
    ("msg", "cat", "expected_prio", "expected_dim", "expected_ev"),
    [
        (
            "Our production system is down during a complete outage!",
            "Technical Issue",
            "Critical",
            "Service downtime",
            "complete outage",
        ),
        (
            "We suffered data loss and all files deleted in our workspace.",
            "Technical Issue",
            "Critical",
            "Data loss",
            "data loss",
        ),
        (
            "Security breach detected: unauthorized access into my admin account!",
            "Account/Login",
            "Critical",
            "Account compromise",
            "security breach",
        ),
        (
            "Repeated transaction failures: my card was charged 3 times at checkout.",
            "Billing/Payment",
            "Critical",
            "Repeated transaction failures",
            "Repeated transaction failures",
        ),
        (
            "Our portal is blocking all customers and we are losing revenue!",
            "Technical Issue",
            "Critical",
            "Business impact",
            "blocking all customers",
        ),
        (
            "My payment failed right when renewing my annual plan.",
            "Billing/Payment",
            "High",
            "Payment failures",
            "payment failed",
        ),
        (
            "My package is delayed past its estimated delivery date.",
            "Delivery/Shipping",
            "Medium",
            "Delivery delays",
            "delayed",
        ),
        (
            "Payment failure while renewing and I need this fixed immediately due to blocking work.",
            "Billing/Payment",
            "Critical",
            "Explicit customer urgency",
            "immediately",
        ),
    ],
)
def test_urgency_dimensions_and_extracted_evidence(
    msg, cat, expected_prio, expected_dim, expected_ev
):
    assessment = assess_urgency(message=msg, category=cat, category_score=0.88)
    assert assessment.priority == expected_prio
    assert expected_dim in assessment.urgency_signals
    assert any(expected_ev.lower() in ev.lower() for ev in assessment.evidence)
    assert "sentiment" in assessment.confidence_note.lower()


def test_explicit_urgency_without_technical_failure_flags_priority_review():
    assessment = assess_urgency(
        message="This is URGENT, please check my subscription note!",
        category="General Inquiry",
        category_score=0.80,
    )
    assert assessment.priority == "High"
    assert assessment.urgency_signals == ("Explicit customer urgency",)
    assert assessment.priority_review_required is True


def test_sla_deadline_lifecycle_custom_targets_and_dashboard_metrics(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "sla_phase15.db")
    mgr = _SLAFakeManager()
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )

    # Default demonstration targets exist
    defaults = service.get_sla_targets()
    assert defaults == {"Critical": 1.0, "High": 4.0, "Medium": 24.0, "Low": 72.0}

    with pytest.raises(ValueError):
        service.update_sla_targets({"Critical": 0.0})

    # Insert controlled-time tickets across departments to simulate Approaching, Overdue, On Track, and Met
    base_now = datetime(2026, 12, 21, 18, 0, 0, tzinfo=timezone.utc)

    # 1. Critical ticket created 50m ago (1h target -> 10m left <= 25% -> Approaching)
    t_crit = service.create_ticket("System is down and blocking all customers from paying!")
    store.update_ticket_fields(t_crit["ticket_id"], {})
    with store._connect() as conn:
        c1_time = format_utc_timestamp(base_now - timedelta(minutes=50))
        d1_time = format_utc_timestamp(base_now + timedelta(minutes=10))
        conn.execute(
            "UPDATE tickets SET created_at = ?, sla_deadline_at = ? WHERE id = ?",
            (c1_time, d1_time, t_crit["ticket_id"]),
        )
        conn.commit()

    # 2. High ticket created 5h ago (4h target -> 1h overdue -> Overdue + Recommended)
    t_high = service.create_ticket("My payment failed while checking out.")
    with store._connect() as conn:
        c2_time = format_utc_timestamp(base_now - timedelta(hours=5))
        d2_time = format_utc_timestamp(base_now - timedelta(hours=1))
        conn.execute(
            "UPDATE tickets SET created_at = ?, sla_deadline_at = ? WHERE id = ?",
            (c2_time, d2_time, t_high["ticket_id"]),
        )
        conn.commit()

    # 3. Low negative-sentiment ticket created 1h ago (72h target -> On Track)
    t_low = service.create_ticket("I am really annoyed by your help center phrasing.")
    with store._connect() as conn:
        c3_time = format_utc_timestamp(base_now - timedelta(hours=1))
        d3_time = format_utc_timestamp(base_now + timedelta(hours=71))
        conn.execute(
            "UPDATE tickets SET created_at = ?, sla_deadline_at = ? WHERE id = ?",
            (c3_time, d3_time, t_low["ticket_id"]),
        )
        conn.commit()

    # Verify per-ticket SLA states at base_now
    s1 = service.get_ticket_sla(service.get_ticket(t_crit["ticket_id"]), now=base_now)
    s2 = service.get_ticket_sla(service.get_ticket(t_high["ticket_id"]), now=base_now)
    s3 = service.get_ticket_sla(service.get_ticket(t_low["ticket_id"]), now=base_now)
    assert s1["sla_status"] == "Approaching"
    assert s1["escalation_status"] == "Recommended"
    assert s2["sla_status"] == "Overdue"
    assert s2["escalation_status"] == "Recommended"
    assert s3["sla_status"] == "On Track"

    # Dashboard metrics reflect exact counts and department performance
    dash = service.get_sla_dashboard_metrics(now=base_now)
    assert dash["critical_open_count"] == 1
    assert dash["approaching_count"] == 1
    assert dash["overdue_open_count"] == 1
    assert dash["awaiting_response_count"] == 3
    assert dash["escalated_count"] == 2
    assert len(dash["department_performance"]) == 3
    assert dash["at_risk_tickets"][0]["priority"] == "Critical"

    # Mark response & escalate Ticket #1 cleanly
    assert service.mark_ticket_responded(t_crit["ticket_id"]) is True
    assert service.escalate_ticket(t_crit["ticket_id"], "Escalated") is True
    after_resp = service.get_ticket_sla(
        service.get_ticket(t_crit["ticket_id"]),
        now=base_now + timedelta(minutes=1),
    )
    assert after_resp["awaiting_response"] is False
    assert after_resp["escalation_status"] == "Escalated"

    # Custom SLA target updates propagate cleanly and compute from creation time
    updated_targets = service.update_sla_targets({"Critical": 2.0, "High": 8.0})
    assert updated_targets["Critical"] == 2.0
    assert updated_targets["High"] == 8.0
    s2_updated = evaluate_ticket_sla(
        service.get_ticket(t_high["ticket_id"]),
        sla_targets=updated_targets,
        now=base_now,
    )
    # Created 5h ago, now 8h target -> 3h remaining -> On Track
    assert s2_updated["sla_status"] == "On Track"
