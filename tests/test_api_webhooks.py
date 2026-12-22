"""Integration tests for Phase 17 FastAPI REST API, security, and outgoing webhooks."""

import hashlib
import hmac
import json

from fastapi.testclient import TestClient
import httpx

from api.app import create_api_app
from core.model_manager import ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from core.webhooks import WebhookDispatcher
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _APIFakeManager(ModelManager):
    """Lightweight deterministic ModelManager tracking cache reuse across API requests."""

    def __init__(self) -> None:
        super().__init__(allow_cuda=False)
        self.raise_internal: bool = False

    def predict(self, key: str, *args, **kwargs):
        if self.raise_internal:
            raise RuntimeError("Secret database connection string leaked?")

        entry = self._registry[key]
        if entry.pipeline_obj is None:
            entry.pipeline_obj = object()
            entry.device = "cpu"
            entry.load_time_ms = 1.5

        text = str(args[0]).lower()
        if key == "classification":
            if "uncertain_token" in text:
                scores = [
                    ("a billing, payment, or invoice matter", 0.31),
                    ("asking a general question about company policy, pricing, or service options", 0.28),
                    ("a technical malfunction, app crash, bug, or service error", 0.20),
                ]
            elif "charged" in text or "payment" in text:
                scores = [
                    ("a billing, payment, or invoice matter", 0.89),
                    ("requesting a product return or monetary refund", 0.06),
                    ("asking a general question about company policy, pricing, or service options", 0.05),
                ]
            else:
                scores = [
                    ("asking a general question about company policy, pricing, or service options", 0.85),
                    ("a billing, payment, or invoice matter", 0.10),
                    ("a software bug, crash, or technical system issue", 0.05),
                ]
            return {
                "output": {
                    "labels": [s[0] for s in scores],
                    "scores": [s[1] for s in scores],
                },
                "model_id": entry.model_id,
                "device": "cpu",
                "load_time_ms": 1.5,
                "inference_time_ms": 4.2,
            }
        if key == "sentiment":
            label = "negative" if ("charged" in text or "deducted" in text) else "neutral"
            return {
                "output": [{"label": label, "score": 0.92}],
                "model_id": entry.model_id,
                "device": "cpu",
                "load_time_ms": 1.2,
                "inference_time_ms": 2.8,
            }
        if key == "embedding":
            return {
                "output": [1.0, 0.0, 0.0, 0.0],
                "model_id": entry.model_id,
                "device": "cpu",
                "load_time_ms": 1.0,
                "inference_time_ms": 1.0,
            }
        raise KeyError(key)


def _make_api_env(
    tmp_path,
    webhook_handler=None,
    webhook_urls=None,
    signing_secret="",
    api_keys=None,
    max_request_bytes=32_768,
    rate_limit_requests=60,
):
    store = SQLiteStore(db_path=tmp_path / "api_test.db")
    mgr = _APIFakeManager()
    client = (
        httpx.Client(transport=httpx.MockTransport(webhook_handler))
        if webhook_handler is not None
        else None
    )
    dispatcher = WebhookDispatcher(
        store=store,
        target_urls=webhook_urls if webhook_urls is not None else [],
        signing_secret=signing_secret,
        max_retries=3,
        backoff_seconds=0.0,
        http_client=client,
    )
    service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
        webhooks=dispatcher,
    )
    api = create_api_app(
        service=service,
        api_keys=api_keys if api_keys is not None else ["test-secret-key"],
        max_request_bytes=max_request_bytes,
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=60,
    )
    return TestClient(api, raise_server_exceptions=False), service, store, mgr


def test_api_authentication_fail_closed_and_rate_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("SWAPDEL_API_KEY", raising=False)
    monkeypatch.delenv("SWAPDEL_API_KEYS", raising=False)

    # Empty configured API keys -> fail closed with 503 (no unauthenticated public API)
    store = SQLiteStore(db_path=tmp_path / "no_auth.db")
    mgr = _APIFakeManager()
    no_auth_service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )
    no_auth_client = TestClient(create_api_app(service=no_auth_service, api_keys=[]))
    assert no_auth_client.get("/api/health").status_code == 503

    # Auth & rate limit tests with valid key
    tc, _, _, _ = _make_api_env(tmp_path, rate_limit_requests=3)
    assert tc.get("/api/tickets").status_code == 401
    assert tc.get("/api/tickets", headers={"X-API-Key": "wrong-key"}).status_code == 403

    # 3 valid requests succeed (X-API-Key or Bearer), 4th hits 429 rate limit
    assert tc.get("/api/health", headers={"X-API-Key": "test-secret-key"}).status_code == 200
    assert (
        tc.get("/api/models", headers={"Authorization": "Bearer test-secret-key"}).status_code
        == 200
    )
    assert tc.get("/api/tickets", headers={"X-API-Key": "test-secret-key"}).status_code == 200
    r4 = tc.get("/api/tickets", headers={"X-API-Key": "test-secret-key"})
    assert r4.status_code == 429
    assert "Retry-After" in r4.headers


def test_all_rest_endpoints_validation_size_limit_and_error_sanitization(tmp_path):
    tc, _, _, mgr = _make_api_env(tmp_path, max_request_bytes=1024)
    headers = {"X-API-Key": "test-secret-key"}

    # OpenAPI schema includes custom title, security, and all 6 endpoints
    spec = tc.get("/openapi.json").json()
    assert spec["info"]["title"] == "Swapdel Ticket Routing API"
    assert "/api/tickets" in spec["paths"]
    assert "/api/tickets/{ticket_id}" in spec["paths"]
    assert "/api/models" in spec["paths"]
    assert "/api/health" in spec["paths"]

    # Reject short/invalid messages & too many metadata keys & oversized payload
    assert tc.post("/api/tickets", json={"message": "hi"}, headers=headers).status_code == 422
    too_many_meta = {f"k{i}": i for i in range(25)}
    assert (
        tc.post(
            "/api/tickets",
            json={"message": "Valid ticket message body", "metadata": too_many_meta},
            headers=headers,
        ).status_code
        == 422
    )
    assert (
        tc.post(
            "/api/tickets",
            json={"message": "A" * 1500},
            headers=headers,
        ).status_code
        == 413
    )

    # POST /api/tickets persists external_ticket_id and metadata using shared pipeline
    r_create = tc.post(
        "/api/tickets",
        json={
            "message": "My payment was deducted twice for order 88.",
            "external_ticket_id": "CRM-441",
            "metadata": {"source": "mobile", "tier": "pro"},
        },
        headers=headers,
    )
    assert r_create.status_code == 201
    created = r_create.json()
    tid = created["ticket_id"]
    assert created["external_ticket_id"] == "CRM-441"
    assert created["metadata"] == {"source": "mobile", "tier": "pro"}
    assert created["predicted_category"] == "Billing/Payment"
    assert created["department"] == "Finance"
    assert created["suggested_priority"] == "High"
    assert created["sentiment"] == "NEGATIVE"
    assert created["models"]["classification"]
    assert created["inference_latency_ms"] > 0

    # GET /api/models reflects loaded state in shared ModelManager
    models_res = tc.get("/api/models", headers=headers)
    assert models_res.status_code == 200
    models_by_key = {m["key"]: m for m in models_res.json()["models"]}
    assert models_by_key["classification"]["status"] == "Loaded"
    assert models_by_key["sentiment"]["status"] == "Loaded"

    # GET /api/tickets and GET /api/tickets/{id}
    list_res = tc.get("/api/tickets?department=Finance", headers=headers)
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1
    assert list_res.json()["tickets"][0]["ticket_id"] == tid

    get_res = tc.get(f"/api/tickets/{tid}", headers=headers)
    assert get_res.status_code == 200
    assert get_res.json()["external_ticket_id"] == "CRM-441"
    assert tc.get("/api/tickets/99999", headers=headers).status_code == 404

    # PATCH /api/tickets/{id} updates status & preserves immutable predicted_category
    patch_res = tc.patch(
        f"/api/tickets/{tid}",
        json={"ticket_status": "In Progress", "reviewer_notes": "Confirmed via API"},
        headers=headers,
    )
    assert patch_res.status_code == 200
    patched = patch_res.json()
    assert patched["ticket_status"] == "In Progress"
    assert patched["predicted_category"] == "Billing/Payment"
    assert tc.patch("/api/tickets/99999", json={"ticket_status": "Resolved"}, headers=headers).status_code == 404

    # GET /api/health confirms connected DB + accurate counts
    health = tc.get("/api/health", headers=headers)
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["database"] == "connected"
    assert health.json()["tickets_count"] == 1

    # Unexpected internal failure hides stack traces / secrets cleanly
    mgr.raise_internal = True
    err_res = tc.post(
        "/api/tickets",
        json={"message": "Valid message triggering internal bug"},
        headers=headers,
    )
    assert err_res.status_code == 500
    assert err_res.json() == {"detail": "Internal server error."}
    assert "Secret database" not in err_res.text


def test_webhook_events_signatures_retries_and_failure_logging(tmp_path):
    captured: list[dict] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "event": request.headers.get("X-Swapdel-Event"),
                "sig": request.headers.get("X-Swapdel-Signature"),
                "body": request.content,
            }
        )
        return httpx.Response(200, json={"received": True})

    secret = "whsec_demo_123"
    tc, service, store, _ = _make_api_env(
        tmp_path,
        webhook_handler=_ok_handler,
        webhook_urls=["https://hooks.example.test/swapdel"],
        signing_secret=secret,
    )
    headers = {"X-API-Key": "test-secret-key"}

    # High-priority + uncertain review message -> triggers created, high_priority, needs_review
    r1 = tc.post(
        "/api/tickets",
        json={"message": "My card was charged twice uncertain_token please check!"},
        headers=headers,
    )
    assert r1.status_code == 201
    tid = r1.json()["ticket_id"]

    # PATCH status change -> triggers ticket.status_changed
    r2 = tc.patch(
        f"/api/tickets/{tid}",
        json={"ticket_status": "Resolved"},
        headers=headers,
    )
    assert r2.status_code == 200

    events_sent = [c["event"] for c in captured]
    assert "ticket.created" in events_sent
    assert "ticket.high_priority" in events_sent
    assert "ticket.needs_review" in events_sent
    assert "ticket.status_changed" in events_sent

    # Verify HMAC-SHA256 signature matches exact payload bytes
    first = captured[0]
    expected_sig = "sha256=" + hmac.new(secret.encode("utf-8"), first["body"], hashlib.sha256).hexdigest()
    assert first["sig"] == expected_sig

    # Verify bounded retries: transient 500 twice then 200 succeeds on attempt 3
    attempts = {"count": 0}

    def _retry_then_ok(_req: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            return httpx.Response(500, text="temporary outage")
        return httpx.Response(202, json={"ok": True})

    flaky_disp = WebhookDispatcher(
        store=store,
        target_urls=["https://hooks.example.test/retry"],
        max_retries=3,
        backoff_seconds=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(_retry_then_ok)),
    )
    retry_out = flaky_disp.dispatch_event("ticket.created", tid, {"ticket_id": tid})
    assert retry_out[0]["status"] == "SUCCESS"
    assert retry_out[0]["attempt_count"] == 3

    # Verify permanent failure stops after max_retries and logs failure to SQLite
    fail_calls = {"count": 0}

    def _always_fail(_req: httpx.Request) -> httpx.Response:
        fail_calls["count"] += 1
        return httpx.Response(502, text="bad gateway")

    failing_disp = WebhookDispatcher(
        store=store,
        target_urls=["https://hooks.example.test/down"],
        max_retries=3,
        backoff_seconds=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(_always_fail)),
    )
    service._webhooks = failing_disp
    res_still_ok = service.create_ticket("What are your business support hours today?")
    assert res_still_ok["ticket_id"] > 0
    assert fail_calls["count"] == 3
    logged = store.list_webhook_deliveries(ticket_id=res_still_ok["ticket_id"])
    assert len(logged) == 1
    assert logged[0]["status"] == "FAILED"
    assert logged[0]["attempt_count"] == 3
    assert "502" in logged[0]["error_message"]
