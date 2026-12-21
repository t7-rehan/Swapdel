"""Unit tests for SQLiteStore, TicketService, HITL review, and feedback analytics."""

import pytest

from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService
from tests.test_model_router import _FakeManager


class _FailingManager:
    def predict(self, key: str, *args, **kwargs):
        raise RuntimeError("Simulated model failure")

    def list_models(self):
        return []


def test_ticket_lifecycle_and_updates(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "phase5_test.db")
    mgr = _FakeManager()
    analyzer = TicketAnalyzer(router=ModelRouter(manager=mgr))
    service = TicketService(analyzer=analyzer, store=store, manager=mgr)

    created = service.create_ticket("I was charged twice on my invoice.")
    tid = created["ticket_id"]
    assert tid == 1

    ticket = service.get_ticket(tid)
    assert ticket is not None
    assert ticket["predicted_category"] == "Billing/Payment"
    assert ticket["final_category"] == "Billing/Payment"
    assert ticket["original_department"] == "Finance"
    assert ticket["assigned_department"] == "Finance"
    assert ticket["suggested_priority"] == "High"
    assert ticket["ticket_status"] == "New"
    assert ticket["review_outcome"] == "PENDING"

    events = store.list_inference_events()
    assert len(events) == 3
    assert all(e["status"] == "SUCCESS" for e in events)

    assert service.update_ticket_status(tid, "In Progress") is True
    assert service.update_department(tid, "Returns Team") is True
    assert service.update_priority(tid, "Medium") is True
    assert service.update_human_review_status(tid, "REVIEWED") is True

    updated = service.get_ticket(tid)
    assert updated["ticket_status"] == "In Progress"
    assert updated["original_department"] == "Finance"
    assert updated["assigned_department"] == "Returns Team"
    assert updated["original_priority"] == "High"
    assert updated["suggested_priority"] == "Medium"
    assert updated["human_review_status"] == "REVIEWED"


def test_human_approval_and_correction_persist_across_restart(tmp_path):
    db_file = tmp_path / "hitl_restart.db"
    mgr = _FakeManager()
    analyzer = TicketAnalyzer(router=ModelRouter(manager=mgr))
    service1 = TicketService(analyzer=analyzer, store=SQLiteStore(db_path=db_file), manager=mgr)

    t1 = service1.create_ticket("I was charged twice on my monthly invoice.")["ticket_id"]
    t2 = service1.create_ticket("Billing statement looks confusing.")["ticket_id"]

    # Approve ticket 1 as-is
    approved = service1.submit_human_review(
        ticket_id=t1,
        reviewer_notes="Confirmed duplicate charge.",
        approve_ai=True,
    )
    assert approved["review_outcome"] == "ACCEPTED"
    assert approved["human_review_status"] == "REVIEWED"
    assert approved["reviewed_at"] is not None

    # Correct ticket 2 category, department, and priority while preserving originals
    corrected = service1.submit_human_review(
        ticket_id=t2,
        final_category="General Inquiry",
        final_department="General Support",
        final_priority="Low",
        ticket_status="In Progress",
        reviewer_notes="Question about billing layout, not an error.",
        approve_ai=False,
    )
    assert corrected["review_outcome"] == "CORRECTED"
    assert corrected["predicted_category"] == "Billing/Payment"
    assert corrected["final_category"] == "General Inquiry"
    assert corrected["original_department"] == "Finance"
    assert corrected["assigned_department"] == "General Support"
    assert corrected["original_priority"] == "Medium"
    assert corrected["suggested_priority"] == "Low"
    assert corrected["ticket_status"] == "In Progress"

    # Simulate application restart with a fresh SQLiteStore and TicketService
    service2 = TicketService(analyzer=analyzer, store=SQLiteStore(db_path=db_file), manager=mgr)
    persisted_t2 = service2.get_ticket(t2)
    assert persisted_t2 is not None
    assert persisted_t2["predicted_category"] == "Billing/Payment"
    assert persisted_t2["final_category"] == "General Inquiry"
    assert persisted_t2["review_outcome"] == "CORRECTED"
    assert persisted_t2["reviewer_notes"] == "Question about billing layout, not an error."

    assert len(service2.filter_tickets(review_outcome="CORRECTED")) == 1
    assert len(service2.filter_tickets(review_outcome="ACCEPTED")) == 1
    assert len(service2.list_feedback_records()) == 2

    analytics = service2.get_review_analytics()
    assert analytics["reviewed_count"] == 2
    assert analytics["accepted_count"] == 1
    assert analytics["corrected_count"] == 1
    assert analytics["accepted_pct"] == pytest.approx(50.0)
    assert analytics["corrected_pct"] == pytest.approx(50.0)
    assert analytics["most_corrected_categories"] == [
        {"category": "Billing/Payment", "corrections": 1}
    ]
    assert analytics["avg_conf_accepted"] == pytest.approx(0.81)
    assert analytics["avg_conf_corrected"] == pytest.approx(0.81)


def test_failed_inference_logs_failed_event(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "fail_test.db")
    analyzer = TicketAnalyzer(router=ModelRouter(manager=_FailingManager()))
    service = TicketService(analyzer=analyzer, store=store, manager=_FailingManager())

    with pytest.raises(RuntimeError):
        service.create_ticket("Please help with my broken account.")

    events = store.list_inference_events()
    assert len(events) == 1
    assert events[0]["status"] == "FAILED"
    assert "Simulated model failure" in events[0]["error_message"]
