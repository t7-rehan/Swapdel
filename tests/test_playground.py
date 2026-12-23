"""Unit and integration tests for Phase 22 AI Model Playground."""

import csv
import io
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core.model_manager import ModelInferenceError, ModelManager
from core.model_router import ModelRouter
from core.playground import (
    build_experiment_record,
    experiments_to_csv_bytes,
    experiments_to_json_bytes,
    validate_playground_params,
)
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _PlaygroundFakeManager(ModelManager):
    """Thread-safe fake ModelManager simulating separate cold load vs warm inference times."""

    def __init__(self) -> None:
        super().__init__(allow_cuda=False)
        self.fail_keys: set[str] = set()
        self.calls: list[tuple[str, str, dict]] = []

    def load_model(self, key: str, device_preference: str = "auto"):
        entry = self._registry[key]
        if entry.pipeline_obj is None:
            entry.pipeline_obj = object()
            entry.device = "cpu"
            entry.load_time_ms = 120.5 if "roberta" in entry.model_id else 45.0
            entry.weights_memory_mb = 475.5 if "roberta" in entry.model_id else 255.4
            entry.resolved_revision = f"sha-{key[:8]}"
        return entry

    def predict(self, key: str, *args, device_preference: str = "auto", **kwargs):
        with self._registry_lock:
            was_loaded = self._registry[key].pipeline_obj is not None
        entry = self.load_model(key, device_preference=device_preference)
        text = str(args[0]) if args else ""
        self.calls.append((key, text, dict(kwargs)))
        if key in self.fail_keys:
            raise ModelInferenceError(f"Simulated execution failure for '{key}'")

        if entry.task == "zero-shot-classification":
            labels = list(kwargs.get("candidate_labels") or ["Billing/Payment", "General Inquiry"])
            scores = [round(0.8 / max(1, len(labels)) + (0.2 if i == 0 else 0.0), 4) for i in range(len(labels))]
            out = {"labels": labels, "scores": scores}
            inf_ms = 32.5
        elif entry.task == "sentiment-analysis":
            if "sst-2" in entry.model_id:
                out = [{"label": "NEGATIVE", "score": 0.94}, {"label": "POSITIVE", "score": 0.06}]
                inf_ms = 14.0
            else:
                out = [
                    {"label": "negative", "score": 0.87},
                    {"label": "neutral", "score": 0.09},
                    {"label": "positive", "score": 0.04},
                ]
                inf_ms = 41.0
        elif entry.task == "sentence-embedding":
            out = [0.1, -0.2, 0.3, 0.4, 0.5, -0.1]
            inf_ms = 9.0
        elif entry.task == "translation":
            out = f"Translated (tokens={kwargs.get('max_new_tokens', 128)}): {text}"
            inf_ms = 60.0
        else:
            raise KeyError(entry.task)

        return {
            "output": out,
            "model_id": entry.model_id,
            "model_revision": entry.resolved_revision or entry.requested_revision,
            "device": entry.device,
            "load_time_ms": 0.0 if was_loaded else (entry.load_time_ms or 0.0),
            "inference_time_ms": inf_ms,
        }


def _make_playground_service(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "pg.db")
    mgr = _PlaygroundFakeManager()
    svc = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr, store=store)),
        store=store,
        manager=mgr,
    )
    return svc, store, mgr


def test_playground_parameter_validation():
    zs = validate_playground_params(
        "zero-shot-classification",
        {"candidate_labels": "Bug, Billing, Bug", "hypothesis_template": "Topic: {}.", "multi_label": True},
    )
    assert zs["candidate_labels"] == ["Bug", "Billing"]
    assert zs["multi_label"] is True

    with pytest.raises(ValueError, match="at least 2"):
        validate_playground_params("zero-shot-classification", {"candidate_labels": "OnlyOne"})
    with pytest.raises(ValueError, match="placeholder"):
        validate_playground_params("zero-shot-classification", {"hypothesis_template": "No braces"})
    with pytest.raises(ValueError, match="between 16 and 256"):
        validate_playground_params("translation", {"max_new_tokens": 512})


def test_single_inference_telemetry_and_isolation_from_tickets(tmp_path):
    svc, _, mgr = _make_playground_service(tmp_path)
    svc.ensure_model_lab_presets()

    # Cold load reports initialization time separately from inference latency
    cold = svc.run_playground_model(
        model_key="classification",
        text="My invoice was charged twice.",
        params={"candidate_labels": "Billing, Shipping, Bug", "multi_label": False},
        device_preference="cpu",
    )
    assert cold["status"] == "SUCCESS"
    assert cold["was_cached"] is False
    assert cold["load_time_ms"] > 0.0
    assert cold["inference_time_ms"] == pytest.approx(32.5)
    assert cold["device"] == "cpu"
    assert cold["model_revision"] == "sha-classifi"
    assert cold["predicted_label"] == "Billing"

    # Warm run reports 0.0 ms load time while preserving initial load metric
    warm = svc.run_playground_model(
        model_key="classification",
        text="Duplicate billing error again.",
        params={"candidate_labels": "Billing, Shipping, Bug"},
        device_preference="cpu",
    )
    assert warm["was_cached"] is True
    assert warm["load_time_ms"] == 0.0
    assert warm["init_load_time_ms"] > 0.0

    # Playground runs never create support tickets or alter production registry
    assert svc.list_tickets() == []
    prod = svc.get_registered_models(include_experimental=False)
    assert len(prod) == 6
    assert all(not m["is_experimental"] for m in prod)


def test_side_by_side_comparison_partial_failure_and_export(tmp_path):
    svc, _, mgr = _make_playground_service(tmp_path)
    models = svc.ensure_model_lab_presets()
    sst2_key = next(
        m["key"] for m in models if "sst-2" in m["model_id"]
    )

    # Incompatible cross-task comparison rejected
    with pytest.raises(ValueError, match="Incompatible comparison tasks"):
        svc.compare_playground_models("classification", "sentiment", "Hello world")

    # Normal side-by-side comparison across RoBERTa and DistilBERT SST-2
    res_a, res_b = svc.compare_playground_models(
        model_key_a="sentiment",
        model_key_b=sst2_key,
        text="My package arrived broken and support never replied.",
        params={"return_all_scores": True},
        device_preference="cpu",
    )
    assert res_a["status"] == "SUCCESS"
    assert res_b["status"] == "SUCCESS"
    assert res_a["weights_memory_mb"] == pytest.approx(475.5)
    assert res_b["weights_memory_mb"] == pytest.approx(255.4)
    assert res_b["inference_time_ms"] < res_a["inference_time_ms"]

    # Simulated failure in Model B does not crash Model A or comparison export
    mgr.fail_keys.add(sst2_key)
    ok_a, fail_b = svc.compare_playground_models(
        model_key_a="sentiment",
        model_key_b=sst2_key,
        text="Testing fault tolerance.",
    )
    assert ok_a["status"] == "SUCCESS"
    assert fail_b["status"] == "FAILED"
    assert "Simulated execution failure" in fail_b["error_message"]

    exp = build_experiment_record(
        mode="compare",
        task="sentiment-analysis",
        text="Testing fault tolerance.",
        params={"return_all_scores": True},
        device_preference="cpu",
        runs=[ok_a, fail_b],
    )
    csv_rows = list(csv.DictReader(io.StringIO(experiments_to_csv_bytes([exp]).decode("utf-8"))))
    assert len(csv_rows) == 2
    assert {r["status"] for r in csv_rows} == {"SUCCESS", "FAILED"}
    parsed_json = json.loads(experiments_to_json_bytes([exp]).decode("utf-8"))
    assert parsed_json[0]["experiment_id"] == exp["experiment_id"]


def test_playground_ui_workflow_comparison_rerun_and_clear(tmp_path, monkeypatch):
    svc, _, _ = _make_playground_service(tmp_path)

    import ui.components as components_ui
    import ui.playground as pg_ui

    for mod in (components_ui, pg_ui):
        monkeypatch.setattr(mod, "get_ticket_service", lambda: svc)

    at = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=30)
    at.run()
    assert not at.exception, at.exception

    at.button(key="nav_Model Playground").click().run()
    assert not at.exception, at.exception

    # Run single-model inference
    at.button(key="pg_run_btn").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["playground_history"]) == 1

    # Switch to Side-by-Side Comparison mode (sentiment models) and run comparison
    at.radio(key="pg_mode").set_value("Side-by-Side Comparison").run()
    at.selectbox(key="pg_model_a").set_value("sentiment").run()
    at.button(key="pg_run_btn").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["playground_history"]) == 2
    assert at.session_state["playground_history"][0]["mode"] == "compare"

    # Replay saved experiment
    at.button(key="pg_rerun_btn").click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["playground_history"]) == 3

    # Clear history
    at.button(key="pg_clear_hist").click().run()
    assert not at.exception, at.exception
    assert at.session_state["playground_history"] == []
