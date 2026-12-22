"""Unit and integration tests for background CSV bulk job management."""

from pathlib import Path
import csv
import io
import threading
import time
from typing import Dict, Optional

import pytest
from streamlit.testing.v1 import AppTest

from core.bulk_jobs import BulkJobManager
from core.model_manager import ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _ThreadSafeBulkFakeManager(ModelManager):
    """Thread-safe fake ModelManager modeling cached weights, concurrency semaphore, and faults."""

    def __init__(self, max_concurrent: int = 2) -> None:
        super().__init__(allow_cuda=False, max_concurrent_inferences=max_concurrent)
        self._stats_lock = threading.Lock()
        self.load_counts: Dict[str, int] = {"classification": 0, "sentiment": 0}
        self.inference_calls: int = 0
        self.in_flight: int = 0
        self.max_in_flight: int = 0
        self.fail_token: Optional[str] = None
        self.row_delay_s: float = 0.0
        self.gate_on_token: Optional[str] = None
        self.gate_entered: Optional[threading.Event] = None
        self.gate_release: Optional[threading.Event] = None

    def ensure_loaded(self, key: str):
        with self._registry_lock:
            entry = self._registry[key]
            if entry.pipeline_obj is None:
                self.load_counts[key] = self.load_counts.get(key, 0) + 1
                entry.pipeline_obj = object()
                entry.device = "cpu"
                entry.load_time_ms = 1.5
            return entry

    def predict(self, key: str, *args, **kwargs):
        self.ensure_loaded(key)
        text = str(args[0])
        if self.gate_on_token and self.gate_on_token in text and key == "classification":
            if self.gate_entered is not None:
                self.gate_entered.set()
            if self.gate_release is not None:
                self.gate_release.wait(timeout=5.0)

        with self._inference_semaphore:
            with self._stats_lock:
                self.in_flight += 1
                self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                if self.row_delay_s > 0:
                    time.sleep(self.row_delay_s)
                if self.fail_token and self.fail_token in text:
                    raise RuntimeError(f"Simulated worker error on token '{self.fail_token}'")
                with self._stats_lock:
                    self.inference_calls += 1
            finally:
                with self._stats_lock:
                    self.in_flight -= 1

        lowered = text.lower()
        if key == "classification":
            if "payment" in lowered or "charged" in lowered:
                scores = [
                    ("a billing, payment, or invoice matter", 0.88),
                    ("requesting a product return or monetary refund", 0.07),
                    ("asking a general question about company policy, pricing, or service options", 0.05),
                ]
            elif "package" in lowered or "delivery" in lowered:
                scores = [
                    ("a package delivery, shipping, or parcel tracking matter", 0.86),
                    ("asking a general question about company policy, pricing, or service options", 0.09),
                    ("a billing, payment, or invoice matter", 0.05),
                ]
            else:
                scores = [
                    ("asking a general question about company policy, pricing, or service options", 0.83),
                    ("a software bug, crash, or technical system issue", 0.11),
                    ("a billing, payment, or invoice matter", 0.06),
                ]
            return {
                "output": {
                    "labels": [s[0] for s in scores],
                    "scores": [s[1] for s in scores],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 2.5,
            }
        if key == "sentiment":
            label = "negative" if ("charged" in lowered or "payment" in lowered) else "neutral"
            return {
                "output": [{"label": label, "score": 0.90}],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "device": "cpu",
                "load_time_ms": 0.0,
                "inference_time_ms": 1.8,
            }
        raise KeyError(key)


def _make_service(tmp_path, max_concurrent: int = 2):
    db_path = tmp_path / "bulk_jobs.db"
    store = SQLiteStore(db_path=db_path)
    manager = _ThreadSafeBulkFakeManager(max_concurrent=max_concurrent)
    analyzer = TicketAnalyzer(router=ModelRouter(manager=manager))
    service = TicketService(analyzer=analyzer, store=store, manager=manager)
    return service, store, manager, db_path


def test_submit_bulk_job_is_non_blocking_with_unique_ids_and_csv_export(tmp_path):
    service, _, manager, _ = _make_service(tmp_path)
    manager.gate_on_token = "GATE_ROW"
    manager.gate_entered = threading.Event()
    manager.gate_release = threading.Event()

    csv_a = (
        "customer_message,customer_reference,ticket_reference\n"
        "\"GATE_ROW My payment was deducted twice.\",C1,EXT-1\n"
        "\"My package has not arrived yet.\",C2,EXT-2\n"
        "\"What are your return policy terms?\",C3,EXT-3\n"
    ).encode("utf-8")
    csv_b = (
        "customer_message,ticket_reference\n"
        "\"My payment failed on invoice two.\",EXT-4\n"
    ).encode("utf-8")

    try:
        t0 = time.perf_counter()
        job_a = service.submit_bulk_job("batch_a.csv", csv_a, batch_size=2)
        submit_elapsed = time.perf_counter() - t0
        job_b = service.submit_bulk_job("batch_b.csv", csv_b, batch_size=1)

        assert submit_elapsed < 1.0
        assert job_a["job_id"].startswith("job-")
        assert job_b["job_id"].startswith("job-")
        assert job_a["job_id"] != job_b["job_id"]
        assert job_a["status"] in ("Queued", "Running")

        assert manager.gate_entered.wait(timeout=3.0)
        running_snapshot = service.get_bulk_job(job_a["job_id"])
        assert running_snapshot["status"] == "Running"
    finally:
        manager.gate_release.set()

    done_a = service.wait_for_bulk_job(job_a["job_id"], timeout=10.0)
    done_b = service.wait_for_bulk_job(job_b["job_id"], timeout=10.0)
    service.shutdown_bulk_jobs(wait=True)

    assert done_a["status"] == "Completed"
    assert done_a["processed_count"] == 3
    assert done_a["remaining_rows"] == 0
    assert done_b["status"] == "Completed"
    assert done_b["processed_count"] == 1

    csv_bytes = service.export_bulk_job_csv(job_a["job_id"])
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(rows) == 3
    assert {r["ticket_reference"] for r in rows} == {"EXT-1", "EXT-2", "EXT-3"}


def test_concurrent_jobs_cache_models_bound_concurrency_and_deduplicate(tmp_path):
    service, _, manager, _ = _make_service(tmp_path, max_concurrent=2)
    manager.row_delay_s = 0.03

    csv_shared = (
        "customer_message,customer_reference,ticket_reference\n"
        "\"My payment was charged twice today.\",C1,DEDUP-1\n"
        "\"My package delivery seems delayed.\",C2,DEDUP-2\n"
        "\"Can I read your billing pricing FAQ?\",C3,DEDUP-3\n"
    ).encode("utf-8")
    csv_other = (
        "customer_message,customer_reference,ticket_reference\n"
        "\"Another package delivery status question.\",C4,OTHER-1\n"
        "\"Payment invoice copy request.\",C5,OTHER-2\n"
    ).encode("utf-8")

    job_1 = service.submit_bulk_job("shared_1.csv", csv_shared, batch_size=2)
    job_2 = service.submit_bulk_job("other.csv", csv_other, batch_size=2)
    # Concurrent duplicate upload referencing identical ticket_reference + payload
    job_3 = service.submit_bulk_job("shared_duplicate.csv", csv_shared, batch_size=2)

    res_1 = service.wait_for_bulk_job(job_1["job_id"], timeout=10.0)
    res_2 = service.wait_for_bulk_job(job_2["job_id"], timeout=10.0)
    res_3 = service.wait_for_bulk_job(job_3["job_id"], timeout=10.0)
    service.shutdown_bulk_jobs(wait=True)

    assert res_1["status"] == "Completed"
    assert res_2["status"] == "Completed"
    assert res_3["status"] == "Completed"

    # Both concurrent threads reuse the cached model instances once per role
    assert manager.load_counts["classification"] == 1
    assert manager.load_counts["sentiment"] == 1
    assert 1 <= manager.max_in_flight <= 2

    # Shared duplicate rows across concurrent job_1 + job_3 create exactly 3 unique tickets (total 5)
    assert len(service.list_tickets()) == 5
    assert (res_1["processed_count"] + res_3["processed_count"]) == 3
    assert (res_1["skipped_count"] + res_3["skipped_count"]) == 3


def test_row_failures_total_failure_state_and_idempotent_failed_row_retry(tmp_path):
    service, _, manager, _ = _make_service(tmp_path)
    manager.fail_token = "TRANSIENT_ERR"

    # 1. All-failed job enters Failed state, then succeeds cleanly on Retry Failed Rows
    all_fail_csv = (
        "customer_message,ticket_reference\n"
        "\"TRANSIENT_ERR first broken request.\",FAIL-1\n"
        "\"TRANSIENT_ERR second broken request.\",FAIL-2\n"
    ).encode("utf-8")
    all_fail_job = service.submit_bulk_job("all_fail.csv", all_fail_csv, batch_size=2)
    failed_res = service.wait_for_bulk_job(all_fail_job["job_id"], timeout=10.0)
    assert failed_res["status"] == "Failed"
    assert failed_res["failed_count"] == 2
    assert failed_res["processed_count"] == 0

    manager.fail_token = None
    requeued = service.retry_bulk_job_failed_rows(all_fail_job["job_id"])
    assert requeued["status"] == "Queued"
    assert requeued["retry_count"] == 1
    recovered = service.wait_for_bulk_job(all_fail_job["job_id"], timeout=10.0)
    assert recovered["status"] == "Completed"
    assert recovered["processed_count"] == 2
    assert recovered["failed_count"] == 0

    # Retrying when no failed/cancelled rows exist is rejected safely
    with pytest.raises(ValueError, match="no failed or cancelled"):
        service.retry_bulk_job_failed_rows(all_fail_job["job_id"])

    # 2. Mixed valid + transient error + invalid message: retry skips already succeeded rows
    manager.fail_token = "TRANSIENT_ERR"
    mixed_csv = (
        "customer_message,ticket_reference\n"
        "\"My payment was charged twice.\",MIX-1\n"
        "\"Package delivery is still stuck.\",MIX-2\n"
        "\"TRANSIENT_ERR payment portal timeout.\",MIX-3\n"
        "\"hi\",MIX-4\n"
    ).encode("utf-8")
    mixed_job = service.submit_bulk_job("mixed.csv", mixed_csv, batch_size=2)
    mixed_done = service.wait_for_bulk_job(mixed_job["job_id"], timeout=10.0)
    assert mixed_done["status"] == "Completed"
    assert mixed_done["processed_count"] == 2
    assert mixed_done["failed_count"] == 2
    calls_before_retry = manager.inference_calls

    manager.fail_token = None
    service.retry_bulk_job_failed_rows(mixed_job["job_id"])
    mixed_retried = service.wait_for_bulk_job(mixed_job["job_id"], timeout=10.0)
    service.shutdown_bulk_jobs(wait=True)

    # Only MIX-3 invoked inference during retry (MIX-4 failed validation; MIX-1 & MIX-2 were untouched)
    assert mixed_retried["status"] == "Completed"
    assert mixed_retried["processed_count"] == 3
    assert mixed_retried["failed_count"] == 1
    assert manager.inference_calls == calls_before_retry + 2  # 1 classification + 1 sentiment for MIX-3
    assert len(service.list_tickets()) == 5  # FAIL-1, FAIL-2, MIX-1, MIX-2, MIX-3


def test_cooperative_cancellation_and_resumption(tmp_path):
    db_path = tmp_path / "cancel.db"
    store = SQLiteStore(db_path=db_path)
    manager = _ThreadSafeBulkFakeManager()
    analyzer = TicketAnalyzer(router=ModelRouter(manager=manager))
    job_mgr = BulkJobManager(analyzer=analyzer, store=store, max_workers=1)

    manager.gate_on_token = "GATE_PAUSE_ROW"
    manager.gate_entered = threading.Event()
    manager.gate_release = threading.Event()

    csv_cancel = (
        "customer_message,ticket_reference\n"
        "\"My payment was charged twice on invoice one.\",CAN-1\n"
        "\"GATE_PAUSE_ROW My package delivery is still delayed today.\",CAN-2\n"
        "\"I need help with my billing invoice receipt.\",CAN-3\n"
        "\"Please check why my account password reset failed.\",CAN-4\n"
    ).encode("utf-8")

    job = job_mgr.submit_job("cancel_test.csv", csv_cancel, batch_size=1)
    assert manager.gate_entered.wait(timeout=3.0)

    # Cancel queued secondary job before it ever starts, plus active running job mid-flight
    queued_job = job_mgr.submit_job(
        "queued_only.csv",
        b"customer_message,ticket_reference\n\"Will not run while queued.\",Q-1\n",
        batch_size=1,
    )
    cancelled_q = job_mgr.cancel_job(queued_job["job_id"])
    assert cancelled_q["status"] == "Cancelled"

    job_mgr.cancel_job(job["job_id"])
    manager.gate_release.set()

    cancelled_res = job_mgr.wait_for_job(job["job_id"], timeout=10.0)
    details = job_mgr.get_job_details(job["job_id"])
    assert cancelled_res["status"] == "Cancelled"
    assert cancelled_res["processed_count"] == 2  # CAN-1 and CAN-2 committed safely
    assert len(details["cancelled_records"]) == 2  # CAN-3 and CAN-4 cancelled

    # Resume cancelled rows via retry_failed_rows without duplicating CAN-1 or CAN-2
    manager.gate_on_token = None
    job_mgr.retry_failed_rows(job["job_id"])
    resumed = job_mgr.wait_for_job(job["job_id"], timeout=10.0)
    job_mgr.shutdown(wait=True)

    assert resumed["status"] == "Completed"
    assert resumed["processed_count"] == 4
    assert resumed["skipped_count"] == 0
    assert len(store.list_tickets()) == 4


def test_job_history_persists_across_restart_and_recovers_stale_jobs(tmp_path):
    service1, store1, _, db_path = _make_service(tmp_path)
    csv_ok = (
        "customer_message,ticket_reference\n"
        "\"My payment was charged twice.\",PER-1\n"
        "\"Package delivery is overdue.\",PER-2\n"
    ).encode("utf-8")
    done_job = service1.submit_bulk_job("persisted.csv", csv_ok, batch_size=2)
    service1.wait_for_bulk_job(done_job["job_id"], timeout=10.0)
    service1.shutdown_bulk_jobs(wait=True)

    # Simulate an interrupted Running job left behind by an abrupt crash before restart
    store1.create_bulk_job_with_rows(
        job_id="job-interrupted1",
        filename="crashed.csv",
        file_hash="deadbeef",
        total_rows=1,
        batch_size=1,
        translate_to_english=False,
        rows=[
            {
                "row_number": 1,
                "raw_message": "Payment portal charged twice before crash.",
                "customer_reference": "C9",
                "external_ticket_ref": "CRASH-1",
                "created_at_input": "",
                "source_row_hash": "hash-crash-1",
                "malformed_error": "",
            }
        ],
    )
    store1.mark_bulk_job_running("job-interrupted1")

    # Fresh service instantiation simulating app restart
    fresh_store = SQLiteStore(db_path=db_path)
    fresh_mgr = _ThreadSafeBulkFakeManager()
    service2 = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=fresh_mgr)),
        store=fresh_store,
        manager=fresh_mgr,
    )

    history = service2.list_bulk_jobs(limit=10)
    assert {j["job_id"] for j in history} >= {done_job["job_id"], "job-interrupted1"}
    persisted_done = service2.get_bulk_job(done_job["job_id"])
    assert persisted_done["status"] == "Completed"
    assert persisted_done["processed_count"] == 2

    # Stale interrupted job was marked Failed cleanly and can be retried after restart
    recovered_stale = service2.get_bulk_job("job-interrupted1")
    assert recovered_stale["status"] == "Failed"
    assert recovered_stale["failed_count"] == 1
    assert "restart" in recovered_stale["error_message"].lower()

    service2.retry_bulk_job_failed_rows("job-interrupted1")
    retried = service2.wait_for_bulk_job("job-interrupted1", timeout=10.0)
    service2.shutdown_bulk_jobs(wait=True)

    assert retried["status"] == "Completed"
    assert retried["processed_count"] == 1
    assert len(service2.list_tickets()) == 3


def test_bulk_upload_ui_renders_populated_jobs_cleanly(tmp_path, monkeypatch):
    service, _, manager, _ = _make_service(tmp_path)
    manager.fail_token = "ROW_ERR"
    csv_mixed = (
        "customer_message,ticket_reference\n"
        "\"My payment was charged twice.\",UI-1\n"
        "\"ROW_ERR billing failure.\",UI-2\n"
    ).encode("utf-8")
    job = service.submit_bulk_job("ui_preview.csv", csv_mixed, batch_size=2)
    service.wait_for_bulk_job(job["job_id"], timeout=10.0)

    # Also test active Running job rendering through @st.fragment
    manager.fail_token = None
    manager.gate_on_token = "GATE_UI_RUN"
    manager.gate_entered = threading.Event()
    manager.gate_release = threading.Event()
    running_job = service.submit_bulk_job(
        "ui_running.csv",
        b'customer_message,ticket_reference\n"GATE_UI_RUN My payment was charged twice.",UI-RUN-1\n',
        batch_size=1,
    )
    assert manager.gate_entered.wait(timeout=3.0)

    try:
        import ui.bulk_upload as bulk_ui
        import ui.components as components_ui

        monkeypatch.setattr(components_ui, "get_ticket_service", lambda: service)
        monkeypatch.setattr(bulk_ui, "get_ticket_service", lambda: service)

        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        at.button(key="nav_Bulk Upload").click().run()
        assert not at.exception, at.exception
        for elem in at.markdown:
            val = elem.value
            if "<div" in val or "<span" in val:
                assert not any(line.startswith("    ") for line in val.splitlines())

        # Switch inspector to completed mixed job & verify Retry Failed Rows action
        at.selectbox(key="bulk_selected_job_id").set_value(job["job_id"]).run()
        assert not at.exception, at.exception
    finally:
        manager.gate_release.set()

    service.wait_for_bulk_job(running_job["job_id"], timeout=10.0)
    service.shutdown_bulk_jobs(wait=True)
