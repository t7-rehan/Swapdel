"""Unit and integration tests for model-native AI explainability and append-only audit trail."""

from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest
from streamlit.testing.v1 import AppTest

from api.app import create_api_app
from core.model_manager import ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _PerturbationSensitiveManager(ModelManager):
    """Fake ModelManager whose zero-shot score changes authentically when text spans are removed."""

    def __init__(self, flat_mode: bool = False) -> None:
        super().__init__(allow_cuda=False)
        self.flat_mode = flat_mode

    def predict(self, key: str, *args, **kwargs):
        text = str(args[0]).lower()
        if key == "classification":
            if self.flat_mode:
                scores = [
                    ("a billing, payment, or invoice matter", 0.55),
                    ("asking a general question about company policy, pricing, or service options", 0.40),
                    ("a package delivery, shipping, or parcel tracking matter", 0.05),
                ]
            else:
                has_payment = "payment" in text
                has_twice = "twice" in text or "duplicate" in text
                if has_payment and has_twice:
                    b, r, g = 0.88, 0.07, 0.05
                elif has_payment:
                    b, r, g = 0.58, 0.25, 0.17
                elif has_twice:
                    b, r, g = 0.46, 0.38, 0.16
                elif "order" in text:
                    b, r, g = 0.28, 0.34, 0.38
                else:
                    b, r, g = 0.32, 0.34, 0.34
                ordered = sorted(
                    [
                        ("a billing, payment, or invoice matter", b),
                        ("requesting a product return or monetary refund", r),
                        ("asking a general question about company policy, pricing, or service options", g),
                    ],
                    key=lambda item: item[1],
                    reverse=True,
                )
                scores = ordered
            return {
                "output": {
                    "labels": [s[0] for s in scores],
                    "scores": [s[1] for s in scores],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "model_revision": "rev-deberta-test",
                "device": "cpu",
                "load_time_ms": 1.0,
                "inference_time_ms": 2.0,
            }
        if key == "sentiment":
            return {
                "output": [{"label": "negative", "score": 0.89}],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "model_revision": "rev-roberta-test",
                "device": "cpu",
                "load_time_ms": 1.0,
                "inference_time_ms": 1.5,
            }
        if key == "embedding":
            return {
                "output": [0.1] * 8,
                "model_id": "sentence-transformers/all-MiniLM-L6-v2",
                "model_revision": "rev-emb-test",
                "device": "cpu",
                "load_time_ms": 1.0,
                "inference_time_ms": 1.0,
            }
        raise KeyError(key)


def _setup_service(tmp_path, flat_mode: bool = False):
    db_path = tmp_path / "explain_audit.db"
    store = SQLiteStore(db_path=db_path)
    mgr = _PerturbationSensitiveManager(flat_mode=flat_mode)
    analyzer = TicketAnalyzer(router=ModelRouter(manager=mgr))
    svc = TicketService(analyzer=analyzer, store=store, manager=mgr)
    return svc, store, db_path


def test_model_native_occlusion_explanation_and_review_gate(tmp_path):
    svc, _, _ = _setup_service(tmp_path, flat_mode=False)
    res = svc.create_ticket(
        "My payment was charged twice on the same order yesterday."
    )
    expl = res["explainability"]

    assert expl["method"] == "model-native-leave-one-span-out-occlusion"
    assert expl["predicted_category"] == "Billing/Payment"
    assert expl["category_model_score"] == pytest.approx(0.88, abs=1e-4)
    assert len(expl["alternative_categories"]) >= 2
    assert expl["confidence"]["top2_margin"] == pytest.approx(0.81, abs=1e-4)
    assert expl["attribution_status"] == "completed"

    # Spans containing "payment" and "twice" dropped the model's score when ablated
    supporting_texts = [s["text"].lower() for s in expl["supporting_spans"]]
    assert any("payment" in t for t in supporting_texts)
    assert any("twice" in t for t in supporting_texts)
    # Neutral span ("the same order" / "yesterday.") caused smaller/zero drop
    drops = [s["score_drop"] for s in expl["supporting_spans"]]
    assert drops == sorted(drops, reverse=True)
    assert all(d >= 0.01 for d in drops)

    # Human review gate explanation cites real rules & numbers
    rev = expl["review_explanation"]
    assert rev["decision"] == "AUTO_APPROVED"
    rule_names = [c["rule"] for c in rev["checks"]]
    assert "Uncertain Fallback Gate" in rule_names
    assert "Minimum Score Threshold" in rule_names
    assert "Top-2 Disambiguation Margin" in rule_names


def test_explainability_never_invents_supporting_spans_when_flat_or_single_token(tmp_path):
    svc_flat, _, _ = _setup_service(tmp_path / "flat", flat_mode=True)
    res_flat = svc_flat.create_ticket(
        "My payment invoice has an extra billing fee for this month."
    )
    expl_flat = res_flat["explainability"]
    assert expl_flat["attribution_status"] == "no_single_span_drop"
    assert expl_flat["supporting_spans"] == []
    assert "did not" in expl_flat["attribution_note"].lower() or "no single span removal" in expl_flat["attribution_note"].lower()

    # Single indivisible token >= 5 chars should not fabricate spans
    svc_single, _, _ = _setup_service(tmp_path / "single", flat_mode=False)
    res_single = svc_single.create_ticket("Help!!", language_override="en")
    expl_single = res_single["explainability"]
    assert expl_single["attribution_status"] == "skipped_single_span"
    assert expl_single["supporting_spans"] == []


def test_append_only_audit_trail_chronology_and_immutability(tmp_path):
    svc, store, db_path = _setup_service(tmp_path)
    created = svc.create_ticket(
        "My payment was charged twice on the same order."
    )
    tid = created["ticket_id"]

    initial_events = svc.get_ticket_audit_trail(tid)
    assert [e["event_type"] for e in initial_events] == [
        "ticket_created",
        "ai_prediction_recorded",
        "department_assigned",
    ]
    assert initial_events[0]["actor"] == "system:ticket_intake"
    assert "deberta" in initial_events[1]["actor"].lower()
    assert initial_events[2]["actor"] == "system:business_rules"

    # Human agent corrects category, department, priority, and status
    svc.submit_human_review(
        ticket_id=tid,
        final_category="Refund/Return",
        final_department="Returns Team",
        final_priority="Critical",
        ticket_status="In Progress",
        reviewer_notes="Customer requested direct refund reversal.",
        approve_ai=False,
        actor="agent:alice",
    )
    svc.update_ticket_status(tid, "Resolved", actor="agent:bob")
    svc.escalate_ticket(tid, escalation_status="Escalated", actor="agent:bob")

    timeline = svc.get_ticket_audit_trail(tid)
    event_types = [e["event_type"] for e in timeline]
    assert event_types[:3] == [
        "ticket_created",
        "ai_prediction_recorded",
        "department_assigned",
    ]
    assert "human_correction" in event_types
    assert "department_changed" in event_types
    assert "priority_changed" in event_types
    assert "status_changed" in event_types
    assert "review_decision" in event_types
    assert "escalation_changed" in event_types
    assert [e["id"] for e in timeline] == sorted(e["id"] for e in timeline)

    # Actors & state transitions preserved accurately
    corr = next(e for e in timeline if e["event_type"] == "human_correction")
    assert corr["actor"] == "agent:alice"
    assert corr["previous_state"]["final_category"] == "Billing/Payment"
    assert corr["new_state"]["final_category"] == "Refund/Return"

    resolved_ev = [e for e in timeline if e["event_type"] == "status_changed"][-1]
    assert resolved_ev["actor"] == "agent:bob"
    assert resolved_ev["previous_state"]["ticket_status"] == "In Progress"
    assert resolved_ev["new_state"]["ticket_status"] == "Resolved"

    # Original AI predictions on both the ticket row and audit record remain untouched
    stored = svc.get_ticket(tid)
    assert stored["predicted_category"] == "Billing/Payment"
    assert stored["original_department"] == "Finance"
    assert stored["original_priority"] == "High"
    assert stored["final_category"] == "Refund/Return"
    assert stored["assigned_department"] == "Returns Team"
    assert stored["suggested_priority"] == "Critical"
    assert timeline[1]["new_state"]["predicted_category"] == "Billing/Payment"

    # SQLite triggers block UPDATE and DELETE on historical audit events
    conn = sqlite3.connect(str(db_path))
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute(
                "UPDATE ticket_audit_events SET summary = 'tampered' WHERE ticket_id = ?",
                (tid,),
            )
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute(
                "DELETE FROM ticket_audit_events WHERE ticket_id = ?",
                (tid,),
            )
    finally:
        conn.close()

    # On-demand span attribution for deferred rows works without altering predictions
    store.set_ticket_explainability(tid, {"attribution_status": "deferred"})
    recomputed = svc.explain_ticket_with_attribution(tid, actor="agent:alice")
    assert recomputed["attribution_status"] == "completed"
    after_expl = svc.get_ticket_audit_trail(tid)
    assert after_expl[-1]["event_type"] == "explainability_generated"
    assert after_expl[-1]["actor"] == "agent:alice"


def test_api_and_ui_expose_explainability_and_chronological_timeline(tmp_path, monkeypatch):
    svc, _, _ = _setup_service(tmp_path)
    app = create_api_app(service=svc, api_keys=["test-key"])
    client = TestClient(app)

    create_resp = client.post(
        "/api/tickets",
        headers={"X-API-Key": "test-key"},
        json={
            "message": "My payment was charged twice on the same order.",
            "external_ticket_id": "EXT-AUDIT-1",
        },
    )
    assert create_resp.status_code == 201
    created_json = create_resp.json()
    tid = created_json["ticket_id"]
    assert created_json["explainability"]["predicted_category"] == "Billing/Payment"
    assert len(created_json["explainability"]["supporting_spans"]) >= 1

    patch_resp = client.patch(
        f"/api/tickets/{tid}",
        headers={"X-API-Key": "test-key"},
        json={"ticket_status": "In Progress", "assigned_department": "Finance"},
    )
    assert patch_resp.status_code == 200

    audit_resp = client.get(
        f"/api/tickets/{tid}/audit",
        headers={"X-API-Key": "test-key"},
    )
    assert audit_resp.status_code == 200
    audit_body = audit_resp.json()
    assert audit_body["ticket_id"] == tid
    actors = [ev["actor"] for ev in audit_body["events"]]
    assert "system:rest_api" in actors
    assert any(ev["event_type"] == "status_changed" for ev in audit_body["events"])

    # UI integration: Ticket Queue renders explainability + expandable Ticket Activity Timeline cleanly
    import ui.components as components_ui
    import ui.new_ticket as new_ticket_ui
    import ui.ticket_queue as queue_ui

    monkeypatch.setattr(components_ui, "get_ticket_service", lambda: svc)
    monkeypatch.setattr(new_ticket_ui, "get_ticket_service", lambda: svc)
    monkeypatch.setattr(queue_ui, "get_ticket_service", lambda: svc)

    at = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=30)
    at.run()
    at.button(key="nav_Ticket Queue").click().run()
    assert not at.exception, at.exception
    for elem in at.markdown:
        val = elem.value
        if "<div" in val or "<span" in val:
            assert not any(line.startswith("    ") for line in val.splitlines())
    expander_labels = [exp.label for exp in at.expander]
    assert any("Activity & Audit Timeline" in lbl for lbl in expander_labels)
