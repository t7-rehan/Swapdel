"""Unit and integration tests for Phase 19 Dynamic Model Routing and Dashboard."""

from pathlib import Path
from typing import Dict, Optional

from fastapi.testclient import TestClient
import pytest
from streamlit.testing.v1 import AppTest

from api.app import create_api_app
from config.settings import (
    CLASSIFIER_MODEL_ID,
    MULTILINGUAL_CLASSIFIER_MODEL_ID,
    ROUTING_STRATEGIES,
    SENTIMENT_MODEL_ID,
)
from core.model_manager import ModelInferenceError, ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _DynamicRoutingFakeManager(ModelManager):
    """Test double supporting primary, alternative, and simulated-failure model keys."""

    def __init__(self) -> None:
        super().__init__(allow_cuda=False)
        self.fail_keys: set[str] = set()
        self.calls: list[tuple[str, str]] = []

    def mark_loaded_for_test(self, key: str, device: str = "cpu", weights_mb: float = 475.5) -> None:
        entry = self._registry[key]
        entry.pipeline_obj = object()
        entry.device = device
        entry.load_time_ms = 5.0
        entry.weights_memory_mb = weights_mb

    def predict(self, key: str, *args, **kwargs):
        text = str(args[0]) if args else ""
        self.calls.append((key, text))
        if key in self.fail_keys:
            raise ModelInferenceError(f"Simulated runtime outage on model slot '{key}'")

        entry = self._registry.get(key)
        model_id = entry.model_id if entry else key

        if "multilingual-MiniLMv2-L6" in key or key in ("classification", "multilingual_classifier"):
            labels = kwargs.get("candidate_labels", [])
            if "positive appreciation or satisfaction" in labels:
                return {
                    "output": {
                        "labels": [
                            "negative complaint, frustration, or dissatisfaction",
                            "a neutral factual question or informational request",
                            "positive appreciation or satisfaction",
                        ],
                        "scores": [0.81, 0.14, 0.05],
                    },
                    "model_id": model_id,
                    "model_revision": "rev-test",
                    "device": "cpu",
                    "load_time_ms": 0.0,
                    "inference_time_ms": 42.0 if "MiniLMv2" in key else 180.0,
                }
            return {
                "output": {
                    "labels": [
                        "a billing, payment, or invoice matter",
                        "asking a general question about company policy, pricing, or service options",
                    ],
                    "scores": [0.86, 0.14],
                },
                "model_id": model_id,
                "model_revision": "rev-test",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 38.0 if "classification" == key else 65.0,
            }

        if "distilbert-base-uncased-finetuned-sst-2-english" in key:
            return {
                "output": [
                    {"label": "NEGATIVE", "score": 0.96},
                    {"label": "POSITIVE", "score": 0.04},
                ],
                "model_id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                "model_revision": "rev-sst2",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 18.0,
            }

        if "distilbert-base-multilingual-cased-sentiments-student" in key:
            return {
                "output": [
                    {"label": "negative", "score": 0.78},
                    {"label": "neutral", "score": 0.15},
                    {"label": "positive", "score": 0.07},
                ],
                "model_id": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
                "model_revision": "rev-lxyuan",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 22.0,
            }

        if key == "sentiment":
            return {
                "output": [
                    {"label": "negative", "score": 0.89},
                    {"label": "neutral", "score": 0.08},
                    {"label": "positive", "score": 0.03},
                ],
                "model_id": SENTIMENT_MODEL_ID,
                "model_revision": "rev-roberta",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 55.0,
            }

        if key in ("embedding", "multilingual_embedding"):
            return {
                "output": [0.2] * 8,
                "model_id": model_id,
                "model_revision": "rev-emb",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 7.0,
            }

        if "translator" in key or "opus-mt" in key:
            return {
                "output": "Double payment was deducted from my order.",
                "model_id": model_id,
                "model_revision": "rev-mt",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 95.0,
            }

        raise KeyError(key)


def _make_service(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "routing.db")
    mgr = _DynamicRoutingFakeManager()
    router = ModelRouter(manager=mgr, store=store)
    analyzer = TicketAnalyzer(router=router)
    svc = TicketService(analyzer=analyzer, store=store, manager=mgr)
    return svc, store, mgr


def test_strategies_select_models_from_measured_stats_and_cache(tmp_path):
    svc, _, mgr = _make_service(tmp_path)
    assert svc.get_routing_strategies() == ROUTING_STRATEGIES

    # Unloaded EN sentiment: Balanced & Accuracy First choose RoBERTa (Macro F1 0.9522),
    # while Speed First (29.9ms) and Resource Efficient (255.4MB) choose DistilBERT SST-2.
    assert svc.preview_routing_plan("sentiment", "en", "Balanced")["selected"]["model_id"] == SENTIMENT_MODEL_ID
    assert svc.preview_routing_plan("sentiment", "en", "Accuracy First")["selected"]["model_id"] == SENTIMENT_MODEL_ID
    speed_plan = svc.preview_routing_plan("sentiment", "en", "Speed First")
    assert speed_plan["selected"]["model_id"] == "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    assert "29.9 ms" in speed_plan["selection_reason"]

    res_cold = svc.preview_routing_plan("sentiment", "en", "Resource Efficient")
    assert res_cold["selected"]["model_id"] == "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

    # Once RoBERTa is already loaded in RAM (+0 MB extra memory), Resource Efficient stays cached!
    mgr.mark_loaded_for_test("sentiment", device="cpu", weights_mb=475.5)
    res_warm = svc.preview_routing_plan("sentiment", "en", "Resource Efficient")
    assert res_warm["selected"]["model_id"] == SENTIMENT_MODEL_ID
    assert "0 MB extra load" in res_warm["selection_reason"]

    # Multilingual HI routing adapts across strategies cleanly without fabricating benchmark scores
    hi_acc = svc.preview_routing_plan("classification", "hi", "Accuracy First")
    hi_spd = svc.preview_routing_plan("classification", "hi", "Speed First")
    assert hi_acc["selected"]["model_id"] == MULTILINGUAL_CLASSIFIER_MODEL_ID
    assert hi_spd["selected"]["model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert hi_spd["selected"]["measured_accuracy"] is None
    assert hi_spd["selected"]["measured_macro_f1"] is None
    assert "no held-out benchmark recorded yet" in hi_spd["selection_reason"].lower()

    # Multilingual sentiment Speed First picks DistilBERT 3-class sentiment over heavy NLI
    hi_sent_spd = svc.preview_routing_plan("sentiment", "hi", "Speed First")
    assert hi_sent_spd["selected"]["model_id"] == "lxyuan/distilbert-base-multilingual-cased-sentiments-student"


def test_hardware_ram_constraint_and_measured_regression_scores(tmp_path, monkeypatch):
    svc, store, _ = _make_service(tmp_path)

    # Simulate constrained RAM (900 MB free -> ~1065 MB mDeBERTa requires ~1438 MB headroom -> blocked)
    monkeypatch.setattr("core.dynamic_routing._available_ram_mb", lambda: 900.0)
    hi_plan = svc.preview_routing_plan("classification", "hi", "Balanced")
    assert hi_plan["selected"]["model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert "ram" in hi_plan["selection_reason"].lower()
    mdeb_alt = next(
        c for c in hi_plan["alternatives"] if c["model_id"] == MULTILINGUAL_CLASSIFIER_MODEL_ID
    )
    assert mdeb_alt["available"] is False
    assert mdeb_alt["ram_tight"] is True

    # Real measured regression report stored in SQLite dynamically updates Accuracy First scoring
    monkeypatch.setattr("core.dynamic_routing._available_ram_mb", lambda: 8192.0)
    store.save_regression_report(
        {
            "task": "zero-shot-classification",
            "dataset_name": "Custom Eval",
            "sample_count": 20,
            "baseline_label": "base",
            "baseline_model_id": MULTILINGUAL_CLASSIFIER_MODEL_ID,
            "baseline_revision": "rev1",
            "baseline_config_hash": "h1",
            "candidate_label": "cand",
            "candidate_model_id": "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
            "candidate_revision": "rev2",
            "candidate_config_hash": "h2",
            "accuracy_delta": 0.05,
            "macro_f1_delta": 0.06,
            "latency_delta_ms": -100.0,
            "has_regression": False,
            "warnings": [],
            "verdict": "PASS",
            "report_markdown": "# ok",
            "report_json": {
                "baseline": {"model_id": MULTILINGUAL_CLASSIFIER_MODEL_ID, "accuracy": 0.85, "macro_f1": 0.84},
                "candidate": {"model_id": "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli", "accuracy": 0.91, "macro_f1": 0.90},
            },
        }
    )
    updated_plan = svc.preview_routing_plan("classification", "hi", "Accuracy First")
    assert updated_plan["selected"]["model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert updated_plan["selected"]["measured_macro_f1"] == pytest.approx(0.90)


def test_previous_failure_bypass_and_live_automatic_fallback(tmp_path):
    svc, store, mgr = _make_service(tmp_path)

    # 1. Live primary failure triggers fallback + records FAILED inference + fallback event
    mgr.fail_keys.add("classification")
    res = svc.create_ticket(
        "My payment was deducted twice for the same order.",
        routing_strategy="Balanced",
    )
    tid = res["ticket_id"]
    clf_decision = res["routing_decisions"]["classification"]
    assert clf_decision["preferred_model_id"] == CLASSIFIER_MODEL_ID
    assert clf_decision["selected_model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert clf_decision["fallback_triggered"] is True
    assert "fallback triggered" in clf_decision["selection_reason"].lower()

    # Accuracy First picks full mDeBERTa-v3-base ahead of lighter L6 fallback when EN primary fails
    acc_plan = svc.preview_routing_plan("classification", "en", "Accuracy First")
    assert acc_plan["selected"]["model_id"] == MULTILINGUAL_CLASSIFIER_MODEL_ID

    # Check persisted routing_events + FAILED inference_events
    r_events = svc.list_routing_events(ticket_id=tid)
    clf_ev = next(e for e in r_events if e["task"] == "classification")
    assert clf_ev["fallback_triggered"] == 1
    assert clf_ev["preferred_model_id"] == CLASSIFIER_MODEL_ID
    assert clf_ev["selected_model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert clf_ev["fallback_events"][0]["from_model_id"] == CLASSIFIER_MODEL_ID

    inf_events = store.list_inference_events()
    assert any(
        ev["model_id"] == CLASSIFIER_MODEL_ID
        and ev["status"] == "FAILED"
        and "outage" in ev["error_message"].lower()
        for ev in inf_events
    )

    # 2. Subsequent requests automatically bypass unhealthy primary model (even after restart from SQLite!)
    fresh_mgr = _DynamicRoutingFakeManager()
    fresh_svc = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=fresh_mgr, store=store)),
        store=store,
        manager=fresh_mgr,
    )
    next_plan = fresh_svc.preview_routing_plan("classification", "en", "Balanced")
    assert next_plan["selected"]["model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert "bypassed unhealthy candidate" in next_plan["selection_reason"].lower()

    # Creating ticket after recovery avoids primary completely on that call (zero failed try needed)
    res2 = fresh_svc.create_ticket(
        "My payment failed again on the invoice portal.",
        routing_strategy="Balanced",
    )
    assert res2["routing_decisions"]["classification"]["selected_model_id"] == "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    assert res2["routing_decisions"]["classification"]["fallback_triggered"] is False
    assert all(k != "classification" for k, _ in fresh_mgr.calls)


def test_api_and_ui_routing_strategy_and_dashboard_rendering(tmp_path, monkeypatch):
    svc, _, _ = _make_service(tmp_path)
    app = create_api_app(service=svc, api_keys=["routing-key"])
    client = TestClient(app)

    create_resp = client.post(
        "/api/tickets",
        headers={"X-API-Key": "routing-key"},
        json={
            "message": "My payment was charged twice for the same order.",
            "routing_strategy": "Speed First",
        },
    )
    assert create_resp.status_code == 201
    body = create_resp.json()
    assert body["routing_strategy"] == "Speed First"
    assert (
        body["routing_decisions"]["sentiment"]["selected_model_id"]
        == "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

    get_resp = client.get(
        f"/api/tickets/{body['ticket_id']}",
        headers={"X-API-Key": "routing-key"},
    )
    assert get_resp.status_code == 200
    assert get_resp.json()["routing_strategy"] == "Speed First"

    # Also trigger a fallback ticket so Dashboard shows both normal & fallback rows
    svc._analyzer._router._manager.fail_keys.add("classification")
    svc.create_ticket(
        "Package delivery is stuck in transit past expected arrival.",
        routing_strategy="Balanced",
    )

    import ui.bulk_upload as bulk_ui
    import ui.components as components_ui
    import ui.dashboard as dashboard_ui
    import ui.model_monitor as monitor_ui
    import ui.new_ticket as new_ticket_ui

    for mod in (components_ui, dashboard_ui, new_ticket_ui, bulk_ui, monitor_ui):
        monkeypatch.setattr(mod, "get_ticket_service", lambda: svc)

    at = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=30)
    at.run()
    assert not at.exception, at.exception

    # Switch to Model Monitor (Model Routing Dashboard tab) and inspect rendered metrics/tables
    at.button(key="nav_Model Monitor").click().run()
    assert not at.exception, at.exception
    for elem in at.markdown:
        val = elem.value
        if "<div" in val or "<span" in val:
            assert not any(line.startswith("    ") for line in val.splitlines())

    # Change strategy selector on interactive planner to Speed First
    at.selectbox(key="monitor_preview_routing_strategy").set_value("Speed First").run()
    assert not at.exception, at.exception

    dash_metrics = svc.get_routing_dashboard_metrics()
    assert dash_metrics["total_routed"] >= 4
    assert dash_metrics["fallback_count"] == 1
