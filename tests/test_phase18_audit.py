"""Phase 18 audit tests: Romanized/mixed languages, concurrency locks, resource caps, KB auth, and DB pagination."""

from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pytest
from streamlit.testing.v1 import AppTest

from api.app import create_api_app
from core.language_detector import AmbiguousLanguageError, UnsupportedLanguageError, detect_language
from core.model_manager import ModelCompatibilityError, ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from scripts.seed_sample_db import seed_sanitized_db
from services.ticket_service import TicketService
from tests.test_api_webhooks import _APIFakeManager


# --- 1. Romanized, Mixed-Language, & Ambiguous Detection ---


def test_romanized_hindi_marathi_and_mixed_language_detection():
    hi_rom = detect_language("Mera order abhi tak nahi aaya, paise do baar kat gaye hai kripya check karo.")
    assert hi_rom.is_supported is True
    assert hi_rom.language_code == "hi"
    assert "Romanized" in hi_rom.language_name

    mr_rom = detect_language("Maza parcel ajun aala nahi, paise donda kaple aahet krupaya check kara.")
    assert mr_rom.is_supported is True
    assert mr_rom.language_code == "mr"
    assert "Romanized" in mr_rom.language_name

    dev_mixed = detect_language("मेरा payment दो बार deduct हो गया please check!")
    assert dev_mixed.is_supported is True
    assert dev_mixed.language_code == "hi"
    assert dev_mixed.is_mixed is True

    # Unidentifiable Latin must NOT blindly fall back to English
    gibberish = detect_language("xzqw blarg florp zxcvb qwert")
    assert gibberish.is_supported is False
    assert gibberish.requires_manual_selection is True

    # Heavy code-switched competing cues request manual selection
    heavy_mix = detect_language("Please tell me why you did not respond because mera order abhi tak nahi aaya.")
    assert heavy_mix.is_supported is False
    assert heavy_mix.requires_manual_selection is True


def test_manual_language_override_resolves_ambiguous_messages(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "manual_lang.db")
    mgr = _APIFakeManager()
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )

    with pytest.raises(AmbiguousLanguageError):
        service.create_ticket("xzqw blarg florp zxcvb")

    # Unsupported non-Latin still blocked
    with pytest.raises(UnsupportedLanguageError):
        service.create_ticket("مرحبا، لم يصل طلبي")

    # Explicit manual override routes cleanly
    created = service.create_ticket(
        "xzqw blarg florp zxcvb payment order",
        language_override="en",
    )
    assert created["analysis"].detected_language == "en"
    assert "Manual" in created["analysis"].language_name


# --- 2. KB Env-Based Access Control ---


def test_kb_access_control_enforcement_and_fail_closed(tmp_path, monkeypatch):
    store = SQLiteStore(db_path=tmp_path / "kb_auth.db")
    mgr = _APIFakeManager()
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )

    # Configured admin key: UI flag alone cannot bypass; valid token required
    monkeypatch.setenv("SWAPDEL_KB_ADMIN_KEY", "kb-secret-xyz")
    monkeypatch.delenv("SWAPDEL_DEPLOYMENT_ENV", raising=False)

    sec_locked = service.get_kb_security_status(auth_token="")
    assert sec_locked["auth_configured"] is True
    assert sec_locked["authenticated"] is False
    assert sec_locked["can_edit"] is False

    with pytest.raises(PermissionError, match="SWAPDEL_KB_ADMIN_KEY"):
        service.upload_kb_document("faq.txt", b"Policy guide text.", is_authorized=True)
    with pytest.raises(PermissionError):
        service.upload_kb_document("faq.txt", b"Policy guide text.", is_authorized=True, auth_token="wrong")
    with pytest.raises(PermissionError):
        service.reindex_kb(is_authorized=True)
    with pytest.raises(PermissionError):
        service.delete_kb_document(1, is_authorized=True)

    # Valid admin credential unlocks uploads, reindex, and delete
    ids = service.upload_kb_document(
        "faq.txt",
        b"Refunds are processed within 3 business days.",
        is_authorized=True,
        auth_token="kb-secret-xyz",
    )
    assert len(ids) == 1
    assert service.reindex_kb(is_authorized=True, auth_token="kb-secret-xyz") == 1
    assert service.delete_kb_document(ids[0], is_authorized=True, auth_token="kb-secret-xyz") is True

    # Hosted/public mode without SWAPDEL_KB_ADMIN_KEY fails closed
    monkeypatch.delenv("SWAPDEL_KB_ADMIN_KEY", raising=False)
    monkeypatch.setenv("SWAPDEL_DEPLOYMENT_ENV", "production")
    with pytest.raises(PermissionError, match="hosted/public mode"):
        service.upload_kb_document("faq.txt", b"Policy guide text.", is_authorized=True)


def test_kb_ui_shows_local_only_or_auth_controls(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("SWAPDEL_KB_ADMIN_KEY", raising=False)
    monkeypatch.delenv("SWAPDEL_DEPLOYMENT_ENV", raising=False)

    at = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=45)
    at.run()
    at.button(key="nav_Knowledge Base").click().run()
    assert not at.exception
    # No deceptive "Authorized KB Editor Mode" toggle remains
    assert "kb_authorized_toggle" not in [t.key for t in at.toggle]
    assert any("Local-Only Development Mode" in w.value for w in at.warning)


# --- 3. ModelManager Concurrency Locks & Experimental Resource Guard ---


def test_concurrent_model_loading_initializes_once_and_limits_inference(monkeypatch):
    init_calls = {"count": 0}
    in_flight = {"cur": 0, "max": 0}
    track_lock = threading.Lock()

    def _slow_pipe_init(task, model_id, device):
        with track_lock:
            init_calls["count"] += 1
        time.sleep(0.05)

        def _runner(text, **kwargs):
            with track_lock:
                in_flight["cur"] += 1
                in_flight["max"] = max(in_flight["max"], in_flight["cur"])
            time.sleep(0.03)
            with track_lock:
                in_flight["cur"] -= 1
            return [{"label": "POSITIVE", "score": 0.9}]

        return _runner

    monkeypatch.setattr("core.model_manager._create_hf_pipeline", _slow_pipe_init)
    mgr = ModelManager(allow_cuda=False, max_concurrent_inferences=2)

    barrier = threading.Barrier(6)
    errors = []

    def _worker(idx: int):
        try:
            barrier.wait(timeout=5)
            out = mgr.predict("sentiment", f"Ticket {idx}")
            assert out["output"][0]["label"] == "POSITIVE"
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert init_calls["count"] == 1
    assert in_flight["max"] <= 2

    mgr.unload_model("sentiment")
    status = {m["key"]: m["status"] for m in mgr.list_models()}
    assert status["sentiment"] == "Unloaded"


def test_experimental_resource_limits_block_huge_checkpoints(monkeypatch):
    mgr = ModelManager(allow_cuda=False, max_experimental_model_mb=500.0)

    monkeypatch.setattr(ModelManager, "_estimate_model_size_mb", staticmethod(lambda _id: 900.0))
    with pytest.raises(ModelCompatibilityError, match="exceeding the 500 MB safety limit"):
        mgr.register_experimental_model("org/too-large-model", "sentiment-analysis")

    monkeypatch.setattr(ModelManager, "_estimate_model_size_mb", staticmethod(lambda _id: 400.0))
    monkeypatch.setattr("core.model_manager._available_ram_mb", lambda: 300.0)
    with pytest.raises(ModelCompatibilityError, match="Insufficient available RAM"):
        mgr.register_experimental_model("org/low-ram-model", "sentiment-analysis")

    monkeypatch.setattr("core.model_manager._available_ram_mb", lambda: 8192.0)
    mgr_warn = ModelManager(allow_cuda=False, max_experimental_model_mb=1500.0)
    monkeypatch.setattr(ModelManager, "_estimate_model_size_mb", staticmethod(lambda _id: 750.0))
    entry = mgr_warn.register_experimental_model("org/mid-large-model", "sentiment-analysis")
    assert "750 MB" in entry.resource_warning


# --- 4. Database-Level LIMIT/OFFSET Pagination & Env API Keys ---


def test_database_level_pagination_and_env_api_keys(tmp_path, monkeypatch):
    store = SQLiteStore(db_path=tmp_path / "paginated.db")
    mgr = _APIFakeManager()
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )

    for i in range(12):
        msg = (
            f"My payment was deducted twice on order {i}."
            if i % 2 == 0
            else f"Can you share support hours question {i}?"
        )
        service.create_ticket(msg)

    # DB-level paginated query returns subset + exact total without slicing full table
    page_rows, total = store.list_tickets_paginated(department="Finance", limit=2, offset=2)
    assert total == 6
    assert len(page_rows) == 2
    assert page_rows[0]["id"] > page_rows[1]["id"]

    # FastAPI reads env-configured comma-separated API keys & honors DB LIMIT/OFFSET
    monkeypatch.setenv("SWAPDEL_API_KEYS", "alpha-key, beta-key")
    api = create_api_app(service=service)
    tc = TestClient(api)
    res = tc.get("/api/tickets?department=Finance&limit=2&offset=2", headers={"X-API-Key": "beta-key"})
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 6
    assert len(body["tickets"]) == 2
    assert body["tickets"][0]["ticket_id"] == page_rows[0]["id"]


def test_sanitized_sample_db_generator_preserves_existing_db(tmp_path):
    target = tmp_path / "sample_demo.db"
    count = seed_sanitized_db(target)
    assert count == 2
    with pytest.raises(FileExistsError):
        seed_sanitized_db(target, overwrite=False)


def test_frontend_performance_optimizations_preserve_accuracy(tmp_path):
    from unittest.mock import patch

    store = SQLiteStore(db_path=tmp_path / "perf_checks.db")
    mgr = _APIFakeManager()
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )
    res1 = service.create_ticket("Double charge on card order 101.")
    res2 = service.create_ticket("Refund not received for order 102.")
    tid1, tid2 = res1["ticket_id"], res2["ticket_id"]

    # Simulate stale/missing embedding version cleanly
    store.upsert_ticket_embedding(tid2, "sentence-transformers/all-MiniLM-L6-v2", "stale-v0", [1.0, 0.0])
    assert service.count_stale_embeddings() == 1

    # auto_backfill=False must NOT invoke ensure_all_embeddings during read-only UI render
    with patch.object(service, "ensure_all_embeddings", side_effect=AssertionError("should not backfill")) as _:
        matches = service.find_similar_tickets(tid1, similarity_threshold=0.0, auto_backfill=False)
        assert isinstance(matches, list)

    # Inference event SQL aggregation matches bounded history
    stats = service.get_inference_event_stats()
    assert stats["total_success"] >= 2
    bounded = service.list_inference_events(limit=1)
    assert len(bounded) == 1

    # Overview single-pass fetch agrees with SLA & review metrics
    ov = service.get_overview_dashboard_data()
    assert ov["sla_metrics"]["total_tickets"] == 2
    assert ov["review_analytics"]["total_tickets"] == 2
