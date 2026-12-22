"""Unit and integration tests for Phase 16 Bulk Ticket Processing."""

import csv
import io

import pytest

from core.bulk_processor import (
    inspect_bulk_csv,
    iter_csv_batches,
    results_to_csv_bytes,
)
from core.model_manager import ModelManager
from core.model_router import ModelRouter
from core.ticket_analyzer import TicketAnalyzer
from database.sqlite_store import SQLiteStore
from services.ticket_service import TicketService


class _BulkCountingFakeManager(ModelManager):
    """Fake ModelManager tracking per-model load counts vs inference calls across bulk batches."""

    def __init__(self) -> None:
        super().__init__(allow_cuda=False)
        self.load_counts: dict[str, int] = {"classification": 0, "sentiment": 0}
        self.inference_calls: int = 0
        self.fail_token: str | None = None

    def ensure_loaded(self, key: str):
        entry = self._registry[key]
        if entry.pipeline_obj is None:
            self.load_counts[key] = self.load_counts.get(key, 0) + 1
            entry.pipeline_obj = object()
            entry.device = "cpu"
            entry.load_time_ms = 2.0
        return entry

    def predict(self, key: str, *args, **kwargs):
        self.ensure_loaded(key)
        text = str(args[0])
        if self.fail_token and self.fail_token in text:
            raise RuntimeError(f"Simulated transient failure on token '{self.fail_token}'")

        self.inference_calls += 1
        lowered = text.lower()
        if key == "classification":
            if "charged" in lowered or "billing" in lowered:
                scores = [
                    ("a billing, payment, or invoice matter", 0.88),
                    ("requesting a product return or monetary refund", 0.08),
                    ("asking a general question about company policy, pricing, or service options", 0.04),
                ]
            elif "package" in lowered or "delivery" in lowered:
                scores = [
                    ("a package delivery, shipping, or parcel tracking matter", 0.86),
                    ("asking a general question about company policy, pricing, or service options", 0.09),
                    ("a billing, payment, or invoice matter", 0.05),
                ]
            else:
                scores = [
                    ("asking a general question about company policy, pricing, or service options", 0.84),
                    ("a software bug, crash, or technical system issue", 0.10),
                    ("a billing, payment, or invoice matter", 0.06),
                ]
            return {
                "output": {
                    "labels": [s[0] for s in scores],
                    "scores": [s[1] for s in scores],
                },
                "model_id": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                "device": "cpu",
                "load_time_ms": 2.0 if self.load_counts["classification"] == 1 else 0.0,
                "inference_time_ms": 3.0,
            }
        if key == "sentiment":
            label = "negative" if ("charged" in lowered or "delayed" in lowered) else "neutral"
            return {
                "output": [{"label": label, "score": 0.91}],
                "model_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "device": "cpu",
                "load_time_ms": 2.0 if self.load_counts["sentiment"] == 1 else 0.0,
                "inference_time_ms": 2.0,
            }
        raise KeyError(key)


def _make_bulk_service(tmp_path) -> tuple[TicketService, SQLiteStore, _BulkCountingFakeManager]:
    store = SQLiteStore(db_path=tmp_path / "bulk_test.db")
    mgr = _BulkCountingFakeManager()
    analyzer = TicketAnalyzer(router=ModelRouter(manager=mgr))
    return TicketService(analyzer=analyzer, store=store, manager=mgr), store, mgr


def test_small_csv_processing_distributions_and_export(tmp_path):
    service, _, mgr = _make_bulk_service(tmp_path)
    csv_bytes = (
        "customer_message,customer_reference,ticket_reference,created_at\n"
        '"My card was charged twice for my order.",CUST-1,TKT-101,2026-12-10 08:30:00\n'
        '"My package delivery has been delayed by four days.",CUST-2,TKT-102,2026-12-11 09:00:00\n'
        '"What are your support hours on holidays?",CUST-3,TKT-103,2026-12-12 10:15:00\n'
    ).encode("utf-8")

    res = service.process_bulk_csv("small_batch.csv", csv_bytes, batch_size=2)
    assert res.total_rows == 3
    assert res.processed_count == 3
    assert res.failed_count == 0
    assert res.skipped_count == 0
    assert res.remaining_rows == 0
    assert res.avg_inference_ms > 0.0
    assert res.category_distribution == {
        "Billing/Payment": 1,
        "Delivery/Shipping": 1,
        "General Inquiry": 1,
    }
    assert res.department_distribution == {
        "Finance": 1,
        "General Support": 1,
        "Logistics": 1,
    }
    assert res.sentiment_distribution == {"NEGATIVE": 2, "NEUTRAL": 1}

    # Verify input references & original creation date persisted cleanly in SQLite
    t1 = service.get_ticket(res.processed_records[0]["ticket_id"])
    assert t1 is not None
    assert t1["customer_reference"] == "CUST-1"
    assert t1["external_ticket_ref"] == "TKT-101"
    assert t1["created_at"] == "2026-12-10 08:30:00"

    # Export CSV round-trips accurately
    exported = results_to_csv_bytes(res.processed_records).decode("utf-8")
    exported_rows = list(csv.DictReader(io.StringIO(exported)))
    assert len(exported_rows) == 3
    assert exported_rows[0]["customer_reference"] == "CUST-1"
    assert exported_rows[0]["assigned_department"] == "Finance"

    # Cached models loaded once, not reloaded per row
    assert mgr.load_counts["classification"] == 1
    assert mgr.load_counts["sentiment"] == 1


def test_large_csv_streaming_batches_without_reloading_models(tmp_path):
    service, _, mgr = _make_bulk_service(tmp_path)
    lines = ["message,customer_reference\n"]
    for i in range(120):
        msg = (
            f"Billing question #{i}: my invoice shows I was charged twice."
            if i % 2 == 0
            else f"Shipping status #{i}: package delayed in transit."
        )
        lines.append(f'"{msg}",C-{i}\n')
    csv_bytes = "".join(lines).encode("utf-8")

    snapshots = []
    res = service.process_bulk_csv(
        "large_120.csv",
        csv_bytes,
        batch_size=25,
        progress_callback=snapshots.append,
    )
    assert res.total_rows == 120
    assert res.processed_count == 120
    assert res.failed_count == 0
    assert len(snapshots) == 5  # 25, 50, 75, 100, 120
    assert snapshots[-1].remaining_rows == 0
    assert mgr.load_counts["classification"] == 1
    assert mgr.load_counts["sentiment"] == 1
    assert len(service.list_tickets()) == 120
    assert len(service.list_bulk_batches()) == 1


def test_csv_validation_memory_guards_and_malformed_rows(tmp_path):
    service, _, _ = _make_bulk_service(tmp_path)

    with pytest.raises(ValueError, match="customer message column"):
        service.inspect_bulk_csv("bad_header.csv", b"foo,bar\n1,2\n")

    with pytest.raises(ValueError, match="no ticket rows"):
        service.inspect_bulk_csv("empty_rows.csv", b"customer_message,customer_reference\n")

    with pytest.raises(ValueError, match="upload limit"):
        inspect_bulk_csv("huge.csv", b"x" * (2 * 1024 * 1024), max_mb=1)

    with pytest.raises(ValueError, match="maximum supported rows"):
        huge_rows = "message\n" + ("Valid customer support message.\n" * 12)
        inspect_bulk_csv("too_many.csv", huge_rows.encode("utf-8"), max_rows=10)

    # Mixed valid + short message + >2000 char message + invalid date + extra column
    too_long = "A" * 2005
    mixed_csv = (
        "customer_message,customer_reference,ticket_reference,created_at\n"
        '"My invoice was charged twice today.",CUST-OK1,REF-1,2026-12-15 11:00:00\n'
        '"hi",CUST-SHORT,REF-2,2026-12-15 11:05:00\n'
        f'"{too_long}",CUST-LONG,REF-3,2026-12-15 11:10:00\n'
        '"Package delivery delayed for order 77.",CUST-BADDATE,REF-4,not-a-valid-date\n'
        '"Extra column bug",CUST-EXTRA,REF-5,2026-12-15 11:15:00,EXTRA_COL\n'
        '"What is your holiday support schedule?",CUST-OK2,REF-6,\n'
    ).encode("utf-8")

    spec = service.inspect_bulk_csv("mixed.csv", mixed_csv)
    assert len(list(iter_csv_batches(spec, batch_size=3))) == 2

    res = service.process_bulk_csv("mixed.csv", mixed_csv, batch_size=3)
    assert res.total_rows == 6
    assert res.processed_count == 2
    assert res.failed_count == 4
    errors_by_ref = {r["customer_reference"]: r["error"] for r in res.failed_records}
    assert "at least 5" in errors_by_ref["CUST-SHORT"]
    assert "exceed 2000" in errors_by_ref["CUST-LONG"]
    assert "Invalid creation date" in errors_by_ref["CUST-BADDATE"]
    assert "extra unescaped column" in errors_by_ref["CUST-EXTRA"].lower()


def test_partial_model_failure_and_retry_deduplication(tmp_path):
    service, store, mgr = _make_bulk_service(tmp_path)
    mgr.fail_token = "SIM_FAIL"

    csv_bytes = (
        "customer_message,customer_reference,ticket_reference\n"
        '"I was charged twice on my card.",CUST-A,EXT-1\n'
        '"My package delivery SIM_FAIL happened.",CUST-B,EXT-2\n'
        '"Please share your refund policy timeline.",CUST-C,EXT-3\n'
    ).encode("utf-8")

    # First run: 2 succeed, 1 fails via simulated model exception
    run1 = service.process_bulk_csv("retry_batch.csv", csv_bytes, batch_size=2)
    assert run1.processed_count == 2
    assert run1.failed_count == 1
    assert run1.skipped_count == 0
    assert "SIM_FAIL" in run1.failed_records[0]["original_message"]
    assert len(service.list_tickets()) == 2
    assert any(e["status"] == "FAILED" for e in store.list_inference_events())

    # Retry same upload after transient issue resolves: 2 skipped, ONLY failed row runs
    mgr.fail_token = None
    run2 = service.process_bulk_csv("retry_batch.csv", csv_bytes, batch_size=2)
    assert run2.skipped_count == 2
    assert run2.processed_count == 1
    assert run2.failed_count == 0
    assert run2.processed_records[0]["ticket_reference"] == "EXT-2"
    assert len(service.list_tickets()) == 3

    # Third identical retry produces zero new inserts or inference runs
    calls_before = mgr.inference_calls
    run3 = service.process_bulk_csv("retry_batch.csv", csv_bytes, batch_size=2)
    assert run3.skipped_count == 3
    assert run3.processed_count == 0
    assert mgr.inference_calls == calls_before
    assert len(service.list_tickets()) == 3
