"""Unit tests for SQLiteStore and TicketService."""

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
    store = SQLiteStore(db_path=tmp_path / "phase2_test.db")
    analyzer = TicketAnalyzer(router=ModelRouter(manager=_FakeManager()))
    service = TicketService(analyzer=analyzer, store=store)

    created = service.create_ticket("I was charged twice on my invoice.")
    tid = created["ticket_id"]
    assert tid == 1

    ticket = service.get_ticket(tid)
    assert ticket is not None
    assert ticket["assigned_department"] == "Finance"
    assert ticket["suggested_priority"] == "High"
    assert ticket["ticket_status"] == "New"

    events = store.list_inference_events()
    assert len(events) == 2
    assert all(e["status"] == "SUCCESS" for e in events)

    assert service.update_ticket_status(tid, "In Progress") is True
    assert service.update_department(tid, "Returns Team") is True
    assert service.update_priority(tid, "Medium") is True
    assert service.update_human_review_status(tid, "REVIEWED") is True

    updated = service.get_ticket(tid)
    assert updated["ticket_status"] == "In Progress"
    assert updated["assigned_department"] == "Returns Team"
    assert updated["suggested_priority"] == "Medium"
    assert updated["human_review_status"] == "REVIEWED"

    filtered = service.filter_tickets(
        search_query="charged twice",
        category="Billing/Payment",
        department="Returns Team",
        ticket_status="In Progress",
    )
    assert len(filtered) == 1

    stats = service.get_overview_stats()
    assert stats["total_tickets"] == 1
    assert stats["top_department"] == "Returns Team"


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
