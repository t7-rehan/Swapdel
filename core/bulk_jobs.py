"""Lightweight non-blocking background job queue for bulk CSV ticket processing."""

from concurrent.futures import Future, ThreadPoolExecutor
import logging
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.settings import (
    BULK_DEFAULT_BATCH_SIZE,
    BULK_JOB_MAX_WORKERS,
    BULK_MAX_BATCH_SIZE,
    BULK_MAX_ROWS_PER_UPLOAD,
    BULK_MAX_UPLOAD_MB,
    DEFAULT_ROUTING_STRATEGY,
)
from core.bulk_processor import (
    BulkCSVSpec,
    _tally,
    build_ticket_storage_payload,
    compute_row_idempotency_hash,
    inspect_bulk_csv,
    iter_csv_batches,
    results_to_csv_bytes,
)
from core.dynamic_routing import validate_routing_strategy
from core.sla import format_utc_timestamp, parse_utc_timestamp
from core.ticket_analyzer import TicketAnalyzer, validate_ticket_message
from database.sqlite_store import SQLiteStore

logger = logging.getLogger("swapdel.bulk_jobs")


def _format_processed_record(row: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a joined bulk_job_rows + tickets row into display/CSV fields."""
    return {
        "ticket_id": row.get("ticket_id"),
        "row_number": row["row_number"],
        "customer_reference": row.get("customer_reference", ""),
        "ticket_reference": row.get("external_ticket_ref", ""),
        "created_at_input": row.get("created_at_input", ""),
        "original_message": row.get("raw_message", ""),
        "detected_language": row.get("language_name") or row.get("detected_language") or "",
        "predicted_category": row.get("predicted_category") or "",
        "category_model_score": row.get("category_model_score") or 0.0,
        "sentiment": row.get("sentiment") or "",
        "sentiment_model_score": row.get("sentiment_model_score") or 0.0,
        "assigned_department": row.get("assigned_department") or "",
        "suggested_priority": row.get("suggested_priority") or "",
        "human_review_status": row.get("human_review_status") or "",
        "priority_reason": row.get("priority_reason") or "",
        "inference_time_ms": round(float(row.get("inference_time_ms") or 0.0), 2),
    }


def _format_failed_record(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "row_number": row["row_number"],
        "ticket_reference": row.get("external_ticket_ref", ""),
        "created_at_input": row.get("created_at_input", ""),
        "original_message": row.get("raw_message", ""),
        "retry_attempts": int(row.get("retry_attempts") or 0),
        "error": row.get("error_message", ""),
    }


def _format_skipped_record(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "row_number": row["row_number"],
        "existing_ticket_id": row.get("ticket_id"),
        "ticket_reference": row.get("external_ticket_ref", ""),
        "created_at_input": row.get("created_at_input", ""),
        "original_message": row.get("raw_message", ""),
        "reason": row.get("error_message")
        or "Already processed (duplicate upload retry or reference).",
    }


class BulkJobManager:
    """Thread-pool background queue persisting progress, cancellation, and retries in SQLite."""

    def __init__(
        self,
        analyzer: TicketAnalyzer,
        store: SQLiteStore,
        max_workers: int = BULK_JOB_MAX_WORKERS,
        get_sla_targets: Optional[Callable[[], Dict[str, float]]] = None,
        get_classification_overrides: Optional[
            Callable[[], Tuple[Optional[float], Optional[str]]]
        ] = None,
    ) -> None:
        self._analyzer = analyzer
        self._store = store
        self._get_sla_targets = get_sla_targets
        self._get_classification_overrides = get_classification_overrides
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="swapdel-bulk",
        )
        self._lock = threading.RLock()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._futures: Dict[str, Future[None]] = {}
        self._shutdown = False
        # Cleanly mark interrupted jobs from a prior process so failed/unprocessed rows can be retried
        self._store.recover_interrupted_bulk_jobs()

    def submit_job(
        self,
        filename: str,
        raw_bytes: bytes,
        batch_size: int = BULK_DEFAULT_BATCH_SIZE,
        translate_to_english: bool = False,
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
        spec: Optional[BulkCSVSpec] = None,
    ) -> Dict[str, Any]:
        """Validate CSV, persist job and parsed rows in SQLite, and enqueue without blocking."""
        with self._lock:
            if self._shutdown:
                raise RuntimeError("BulkJobManager has already been shut down.")

        norm_strategy = validate_routing_strategy(routing_strategy)
        batch_sz = int(batch_size)
        if batch_sz < 1 or batch_sz > BULK_MAX_BATCH_SIZE:
            raise ValueError(f"Batch size must be between 1 and {BULK_MAX_BATCH_SIZE}.")

        csv_spec = spec or inspect_bulk_csv(
            filename=filename,
            raw_bytes=raw_bytes,
            max_mb=BULK_MAX_UPLOAD_MB,
            max_rows=BULK_MAX_ROWS_PER_UPLOAD,
        )

        persisted_rows: List[Dict[str, Any]] = []
        for parsed_chunk in iter_csv_batches(csv_spec, batch_size=batch_sz):
            for row in parsed_chunk:
                persisted_rows.append(
                    {
                        "row_number": row.row_number,
                        "raw_message": row.message,
                        "customer_reference": row.customer_reference,
                        "external_ticket_ref": row.ticket_reference,
                        "created_at_input": row.created_at_raw,
                        "source_row_hash": compute_row_idempotency_hash(
                            csv_spec.file_hash, row
                        ),
                        "malformed_error": row.malformed_error,
                    }
                )

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        job_record = self._store.create_bulk_job_with_rows(
            job_id=job_id,
            filename=csv_spec.filename,
            file_hash=csv_spec.file_hash,
            total_rows=csv_spec.total_rows,
            batch_size=batch_sz,
            translate_to_english=translate_to_english,
            rows=persisted_rows,
            routing_strategy=norm_strategy,
        )
        self._enqueue(job_id)
        return job_record

    def _enqueue(self, job_id: str) -> None:
        with self._lock:
            if self._shutdown:
                raise RuntimeError("BulkJobManager has already been shut down.")
            self._cancel_events[job_id] = threading.Event()
            future = self._executor.submit(self._execute_job, job_id)
            self._futures[job_id] = future

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Request cooperative cancellation for a queued or running job."""
        with self._lock:
            ev = self._cancel_events.setdefault(job_id, threading.Event())
            ev.set()
        return self._store.request_bulk_job_cancel(job_id)

    def retry_failed_rows(self, job_id: str) -> Dict[str, Any]:
        """Re-enqueue only FAILED/CANCELLED rows for an existing job without duplicating successes."""
        with self._lock:
            if self._shutdown:
                raise RuntimeError("BulkJobManager has already been shut down.")
            snapshot = self._store.reset_bulk_job_failed_rows(job_id)
            self._enqueue(job_id)
            return snapshot

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return live DB status and counters for a single background job."""
        return self._store.get_bulk_job(job_id)

    def list_jobs(
        self, limit: int = 25, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List background bulk jobs ordered newest-first."""
        return self._store.list_bulk_jobs(limit=limit, status=status)

    def get_job_details(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return job metadata, categorized row lists, and live distributions."""
        job = self._store.get_bulk_job(job_id)
        if not job:
            return None
        rows = self._store.list_bulk_job_rows(job_id)
        processed = [
            _format_processed_record(r) for r in rows if r["status"] == "PROCESSED"
        ]
        failed = [_format_failed_record(r) for r in rows if r["status"] == "FAILED"]
        skipped = [_format_skipped_record(r) for r in rows if r["status"] == "SKIPPED"]
        cancelled = [r for r in rows if r["status"] == "CANCELLED"]
        pending = [r for r in rows if r["status"] == "PENDING"]
        return {
            "job": job,
            "processed_records": processed,
            "failed_records": failed,
            "skipped_records": skipped,
            "cancelled_records": cancelled,
            "pending_records": pending,
            "category_distribution": _tally(processed, "predicted_category"),
            "department_distribution": _tally(processed, "assigned_department"),
            "sentiment_distribution": _tally(processed, "sentiment"),
        }

    def export_job_csv_bytes(self, job_id: str) -> bytes:
        """Export completed ticket predictions for a job as UTF-8 CSV bytes."""
        details = self.get_job_details(job_id)
        if not details:
            raise KeyError(f"Bulk job '{job_id}' not found.")
        return results_to_csv_bytes(details["processed_records"])

    def wait_for_job(
        self, job_id: str, timeout: Optional[float] = 30.0
    ) -> Optional[Dict[str, Any]]:
        """Wait for a background job future (primarily for deterministic tests)."""
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            future.result(timeout=timeout)
        return self._store.get_bulk_job(job_id)

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully shut down the background worker pool."""
        with self._lock:
            self._shutdown = True
            for ev in self._cancel_events.values():
                ev.set()
        self._executor.shutdown(wait=wait)

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
        if ev is not None and ev.is_set():
            return True
        current = self._store.get_bulk_job(job_id)
        return bool(
            current
            and (current.get("cancel_requested") or current.get("status") == "Cancelled")
        )

    def _process_single_row(
        self,
        row: Dict[str, Any],
        batch_id: Optional[int],
        translate_to_english: bool,
        sla_targets: Optional[Dict[str, float]],
        unc_thresh: Optional[float],
        hyp_tmpl: Optional[str],
        routing_strategy: str = DEFAULT_ROUTING_STRATEGY,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
        row_num = int(row["row_number"])
        if row.get("malformed_error"):
            return (
                None,
                None,
                {
                    "row_number": row_num,
                    "status": "FAILED",
                    "error_message": str(row["malformed_error"]),
                    "attempt_delta": 1,
                    "inference_time_ms": 0.0,
                },
            )

        try:
            cleaned = validate_ticket_message(row.get("raw_message", ""))
            created_at_sql: Optional[str] = None
            created_raw = row.get("created_at_input", "")
            if created_raw:
                parsed_dt = parse_utc_timestamp(created_raw)
                if parsed_dt is None:
                    raise ValueError(f"Invalid creation date format: '{created_raw}'.")
                created_at_sql = format_utc_timestamp(parsed_dt)

            analysis = self._analyzer.analyze(
                cleaned,
                translate_to_english=translate_to_english,
                uncertain_score_threshold=unc_thresh,
                hypothesis_template=hyp_tmpl,
                sla_targets=sla_targets,
                routing_strategy=routing_strategy,
                include_explainability=False,
            )
            extra: Dict[str, Any] = {
                "bulk_batch_id": batch_id,
                "customer_reference": row.get("customer_reference", ""),
                "external_ticket_ref": row.get("external_ticket_ref", ""),
                "source_row_hash": row["source_row_hash"],
            }
            if created_at_sql:
                extra["created_at"] = created_at_sql
            record, events = build_ticket_storage_payload(analysis, extra=extra)
            return (
                record,
                events,
                {
                    "row_number": row_num,
                    "status": "PROCESSED",
                    "error_message": "",
                    "attempt_delta": 1,
                    "inference_time_ms": round(analysis.inference_time_ms, 2),
                },
            )
        except Exception as exc:
            return (
                None,
                None,
                {
                    "row_number": row_num,
                    "status": "FAILED",
                    "error_message": str(exc),
                    "attempt_delta": 1,
                    "inference_time_ms": 0.0,
                },
            )

    def _execute_job(self, job_id: str) -> None:
        if self._is_cancelled(job_id):
            self._store.finalize_bulk_job(
                job_id, status="Cancelled", error_message="Cancelled before execution."
            )
            return

        job = self._store.mark_bulk_job_running(job_id)
        if not job or job["status"] != "Running":
            if job and job["status"] == "Cancelled":
                return
            self._store.finalize_bulk_job(
                job_id, status="Cancelled", error_message="Cancelled before execution."
            )
            return

        try:
            batch_size = max(1, int(job.get("batch_size") or BULK_DEFAULT_BATCH_SIZE))
            translate = bool(job.get("translate_to_english"))
            strategy = str(job.get("routing_strategy") or DEFAULT_ROUTING_STRATEGY)
            batch_id = job.get("batch_id")
            sla_targets = self._get_sla_targets() if self._get_sla_targets else None
            unc_thresh, hyp_tmpl = (
                self._get_classification_overrides()
                if self._get_classification_overrides
                else (None, None)
            )
            pending_rows = self._store.list_bulk_job_rows(job_id, status="PENDING")
            cancelled_mid_run = False

            for start in range(0, len(pending_rows), batch_size):
                if self._is_cancelled(job_id):
                    cancelled_mid_run = True
                    break

                chunk = pending_rows[start : start + batch_size]
                existing_hashes = self._store.find_processed_row_hashes(
                    [r["source_row_hash"] for r in chunk]
                )
                seen_in_chunk: set[str] = set()
                records_to_insert: List[Dict[str, Any]] = []
                event_groups: List[List[Dict[str, Any]]] = []
                ticket_row_numbers: List[int] = []
                row_updates: List[Dict[str, Any]] = []

                for row in chunk:
                    if self._is_cancelled(job_id):
                        cancelled_mid_run = True
                        break

                    r_hash = row["source_row_hash"]
                    row_num = int(row["row_number"])
                    if r_hash in existing_hashes or r_hash in seen_in_chunk:
                        row_updates.append(
                            {
                                "row_number": row_num,
                                "status": "SKIPPED",
                                "ticket_id": existing_hashes.get(r_hash),
                                "error_message": "Already processed (duplicate upload retry or reference).",
                                "attempt_delta": 0,
                                "inference_time_ms": 0.0,
                            }
                        )
                        continue

                    rec, events, upd = self._process_single_row(
                        row=row,
                        batch_id=batch_id,
                        translate_to_english=translate,
                        sla_targets=sla_targets,
                        unc_thresh=unc_thresh,
                        hyp_tmpl=hyp_tmpl,
                        routing_strategy=strategy,
                    )
                    if rec is not None and events is not None:
                        seen_in_chunk.add(r_hash)
                        records_to_insert.append(rec)
                        event_groups.append(events)
                        ticket_row_numbers.append(row_num)
                    row_updates.append(upd)

                if row_updates:
                    self._store.commit_bulk_job_chunk(
                        job_id=job_id,
                        records=records_to_insert,
                        event_groups=event_groups,
                        ticket_row_numbers=ticket_row_numbers,
                        row_updates=row_updates,
                    )

                if cancelled_mid_run:
                    break

            if cancelled_mid_run or self._is_cancelled(job_id):
                self._store.finalize_bulk_job(
                    job_id,
                    status="Cancelled",
                    error_message="Job cancelled safely by user.",
                )
                return

            final_job = self._store.get_bulk_job(job_id) or {}
            processed_n = int(final_job.get("processed_count", 0))
            skipped_n = int(final_job.get("skipped_count", 0))
            failed_n = int(final_job.get("failed_count", 0))
            total_n = int(final_job.get("total_rows", 0))
            if total_n > 0 and processed_n == 0 and skipped_n == 0 and failed_n > 0:
                self._store.finalize_bulk_job(
                    job_id,
                    status="Failed",
                    error_message=f"All {failed_n} row(s) failed during processing.",
                )
            else:
                self._store.finalize_bulk_job(job_id, status="Completed", error_message="")
        except Exception as exc:
            logger.exception("Bulk job %s failed unexpectedly: %s", job_id, exc)
            self._store.finalize_bulk_job(
                job_id, status="Failed", error_message=str(exc)
            )
