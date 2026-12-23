"""Streaming CSV validation, batch processing helpers, deduplication, and CSV export."""

import csv
from dataclasses import dataclass
import hashlib
import io
from typing import Any, Callable, Dict, Iterator, List, Optional

from config.settings import (
    BULK_DEFAULT_BATCH_SIZE,
    BULK_MAX_BATCH_SIZE,
    BULK_MAX_ROWS_PER_UPLOAD,
    BULK_MAX_UPLOAD_MB,
    CLASSIFIER_MODEL_ID,
    SENTIMENT_MODEL_ID,
)
from core.sla import format_utc_timestamp, parse_utc_timestamp
from core.ticket_analyzer import TicketAnalysisResult, TicketAnalyzer, validate_ticket_message
from database.sqlite_store import SQLiteStore

_MESSAGE_ALIASES = (
    "customer_message",
    "message",
    "ticket_message",
    "description",
    "complaint",
    "text",
    "body",
)
_CUSTOMER_REF_ALIASES = (
    "customer_reference",
    "customer_ref",
    "customer_id",
    "user_id",
    "account_id",
    "customer",
)
_TICKET_REF_ALIASES = (
    "ticket_reference",
    "ticket_ref",
    "external_ticket_id",
    "external_id",
    "reference_id",
    "ref_id",
)
_CREATED_AT_ALIASES = (
    "created_at",
    "creation_date",
    "created_date",
    "timestamp",
    "date",
)


@dataclass(frozen=True)
class BulkCSVSpec:
    """Validated metadata and column mapping for a bulk CSV upload."""

    filename: str
    file_hash: str
    total_rows: int
    message_col: str
    customer_ref_col: Optional[str]
    ticket_ref_col: Optional[str]
    created_at_col: Optional[str]
    decoded_text: str
    preview_rows: List[Dict[str, str]]


@dataclass(frozen=True)
class BulkInputRow:
    """Single row parsed from an uploaded CSV preserving original inputs."""

    row_number: int
    message: str
    customer_reference: str
    ticket_reference: str
    created_at_raw: str
    malformed_error: str = ""


@dataclass(frozen=True)
class BulkProgressSnapshot:
    """Real-time progress state emitted during batch processing."""

    total_rows: int
    processed_count: int
    failed_count: int
    skipped_count: int
    remaining_rows: int
    avg_inference_ms: float


@dataclass
class BulkProcessingResult:
    """Final aggregated report and export payload for a bulk CSV job."""

    batch_id: int
    filename: str
    file_hash: str
    total_rows: int
    processed_count: int
    failed_count: int
    skipped_count: int
    remaining_rows: int
    avg_inference_ms: float
    total_elapsed_ms: float
    processed_records: List[Dict[str, Any]]
    failed_records: List[Dict[str, Any]]
    skipped_records: List[Dict[str, Any]]
    category_distribution: Dict[str, int]
    department_distribution: Dict[str, int]
    sentiment_distribution: Dict[str, int]


def _pick_column(fieldnames: List[str], aliases: tuple[str, ...]) -> Optional[str]:
    norm_map = {col.strip().lower(): col for col in fieldnames if col and col.strip()}
    for alias in aliases:
        if alias in norm_map:
            return norm_map[alias]
    return None


def _is_blank_row(raw_row: Dict[Any, Any]) -> bool:
    for key, val in raw_row.items():
        if key is None and val:
            return False
        if isinstance(val, str) and val.strip():
            return False
    return True


def inspect_bulk_csv(
    filename: str,
    raw_bytes: bytes,
    max_mb: int = BULK_MAX_UPLOAD_MB,
    max_rows: int = BULK_MAX_ROWS_PER_UPLOAD,
) -> BulkCSVSpec:
    """Validate CSV size, encoding, required headers, and row count without full DataFrame copies."""
    if not filename or not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    max_bytes = int(max_mb) * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"CSV file exceeds the {max_mb} MB upload limit ({len(raw_bytes) / (1024 * 1024):.1f} MB received)."
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV file must be valid UTF-8 text.") from exc

    if not decoded.strip():
        raise ValueError("CSV file contains no readable rows.")

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise ValueError("CSV file is missing a header row.")

    clean_headers = [h for h in reader.fieldnames if h is not None]
    msg_col = _pick_column(clean_headers, _MESSAGE_ALIASES)
    if not msg_col:
        raise ValueError(
            "CSV must include a customer message column (e.g. 'customer_message' or 'message')."
        )

    cust_col = _pick_column(clean_headers, _CUSTOMER_REF_ALIASES)
    tkt_col = _pick_column(clean_headers, _TICKET_REF_ALIASES)
    date_col = _pick_column(clean_headers, _CREATED_AT_ALIASES)

    total_rows = 0
    preview: List[Dict[str, str]] = []
    for raw_row in reader:
        if _is_blank_row(raw_row):
            continue
        total_rows += 1
        if total_rows > max_rows:
            raise ValueError(
                f"CSV exceeds maximum supported rows per upload ({max_rows} rows)."
            )
        if len(preview) < 5:
            preview.append(
                {
                    "row": str(total_rows),
                    "message": str(raw_row.get(msg_col) or "").strip(),
                    "customer_reference": str(raw_row.get(cust_col) or "").strip() if cust_col else "",
                    "ticket_reference": str(raw_row.get(tkt_col) or "").strip() if tkt_col else "",
                    "created_at": str(raw_row.get(date_col) or "").strip() if date_col else "",
                }
            )

    if total_rows == 0:
        raise ValueError("CSV file contains headers only and no ticket rows.")

    return BulkCSVSpec(
        filename=filename,
        file_hash=hashlib.sha256(raw_bytes).hexdigest(),
        total_rows=total_rows,
        message_col=msg_col,
        customer_ref_col=cust_col,
        ticket_ref_col=tkt_col,
        created_at_col=date_col,
        decoded_text=decoded,
        preview_rows=preview,
    )


def iter_csv_batches(
    spec: BulkCSVSpec, batch_size: int = BULK_DEFAULT_BATCH_SIZE
) -> Iterator[List[BulkInputRow]]:
    """Yield bounded batches of parsed rows from decoded CSV text."""
    if batch_size < 1 or batch_size > BULK_MAX_BATCH_SIZE:
        raise ValueError(f"Batch size must be between 1 and {BULK_MAX_BATCH_SIZE}.")

    reader = csv.DictReader(io.StringIO(spec.decoded_text))
    batch: List[BulkInputRow] = []
    row_num = 0
    for raw_row in reader:
        if _is_blank_row(raw_row):
            continue
        row_num += 1
        malformed = ""
        if None in raw_row and raw_row[None]:
            malformed = "Malformed CSV row: extra unescaped column values detected."

        msg_val = raw_row.get(spec.message_col)
        if msg_val is None:
            malformed = malformed or "Malformed CSV row: missing message field."
            msg_str = ""
        else:
            msg_str = str(msg_val).strip()

        cust_str = (
            str(raw_row.get(spec.customer_ref_col) or "").strip()
            if spec.customer_ref_col
            else ""
        )
        tkt_str = (
            str(raw_row.get(spec.ticket_ref_col) or "").strip()
            if spec.ticket_ref_col
            else ""
        )
        date_str = (
            str(raw_row.get(spec.created_at_col) or "").strip()
            if spec.created_at_col
            else ""
        )

        batch.append(
            BulkInputRow(
                row_number=row_num,
                message=msg_str,
                customer_reference=cust_str,
                ticket_reference=tkt_str,
                created_at_raw=date_str,
                malformed_error=malformed,
            )
        )
        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


def compute_row_idempotency_hash(file_hash: str, row: BulkInputRow) -> str:
    """Build deterministic idempotency hash preventing duplicate inserts on upload retry."""
    if row.ticket_reference:
        parts = ("ref", row.ticket_reference, row.customer_reference, row.message, row.created_at_raw)
    else:
        parts = ("file", file_hash, str(row.row_number), row.message, row.customer_reference, row.created_at_raw)
    payload = "\x1f".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_ticket_storage_payload(
    analysis: TicketAnalysisResult,
    extra: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Build SQLite ticket dict and inference event rows without duplicating mapping logic."""
    record: Dict[str, Any] = {
        "original_message": analysis.message,
        "predicted_category": analysis.predicted_category,
        "final_category": analysis.predicted_category,
        "category_model_score": analysis.category_model_score,
        "alternative_scores": analysis.alternative_categories,
        "sentiment": analysis.predicted_sentiment,
        "sentiment_model_score": analysis.sentiment_model_score,
        "sentiment_scores": analysis.sentiment_scores,
        "original_department": analysis.assigned_department,
        "assigned_department": analysis.assigned_department,
        "original_priority": analysis.suggested_priority,
        "suggested_priority": analysis.suggested_priority,
        "priority_reason": analysis.priority_reason,
        "urgency_signals": analysis.urgency_signals,
        "urgency_evidence": analysis.urgency_evidence,
        "priority_basis": analysis.priority_basis,
        "priority_confidence_note": analysis.priority_confidence_note,
        "priority_review_required": analysis.priority_review_required,
        "escalation_status": (
            "Recommended" if analysis.suggested_priority == "Critical" else "None"
        ),
        "human_review_status": analysis.human_review_status,
        "review_reason": analysis.review_reason,
        "review_outcome": "PENDING",
        "ticket_status": "New",
        "detected_language": analysis.detected_language,
        "language_name": analysis.language_name,
        "translated_message": analysis.translated_message,
        "translation_model_id": analysis.translation_model_id,
        "model_ids": {
            "classification": analysis.classifier_model_id,
            "sentiment": analysis.sentiment_model_id,
            **(
                {"translation": analysis.translation_model_id}
                if analysis.translation_model_id
                else {}
            ),
        },
        "model_revisions": analysis.model_revisions,
        "inference_config": analysis.inference_config,
        "config_hash": analysis.config_hash,
        "explainability": analysis.explainability,
        "routing_strategy": getattr(analysis, "routing_strategy", "Balanced"),
        "routing_decisions": getattr(analysis, "routing_decisions", {}),
        "model_loading_time_ms": analysis.model_loading_time_ms,
        "inference_time_ms": analysis.inference_time_ms,
    }
    if extra:
        record.update(extra)

    events: List[Dict[str, Any]] = [
        {
            "model_id": analysis.classifier_model_id,
            "model_revision": analysis.classifier_revision,
            "task": "zero-shot-classification",
            "config_hash": analysis.config_hash,
            "config_snapshot": analysis.inference_config,
            "model_loading_time_ms": analysis.classifier_load_ms,
            "inference_time_ms": analysis.classifier_inference_ms,
            "status": "SUCCESS",
        },
        {
            "model_id": analysis.sentiment_model_id,
            "model_revision": analysis.sentiment_revision,
            "task": "sentiment-analysis",
            "config_hash": analysis.config_hash,
            "config_snapshot": analysis.inference_config,
            "model_loading_time_ms": analysis.sentiment_load_ms,
            "inference_time_ms": analysis.sentiment_inference_ms,
            "status": "SUCCESS",
        },
    ]
    if analysis.translation_model_id:
        events.append(
            {
                "model_id": analysis.translation_model_id,
                "model_revision": analysis.translation_revision,
                "task": "translation",
                "config_hash": analysis.config_hash,
                "config_snapshot": analysis.inference_config,
                "model_loading_time_ms": analysis.translation_load_ms,
                "inference_time_ms": analysis.translation_inference_ms,
                "status": "SUCCESS",
            }
        )
    for task_role, dec in (getattr(analysis, "routing_decisions", {}) or {}).items():
        if not isinstance(dec, dict):
            continue
        for fb in dec.get("fallback_events", []):
            events.append(
                {
                    "model_id": fb.get("from_model_id", "unknown"),
                    "model_revision": "",
                    "task": f"{task_role}-fallback-trigger",
                    "config_hash": analysis.config_hash,
                    "config_snapshot": analysis.inference_config,
                    "model_loading_time_ms": 0.0,
                    "inference_time_ms": 0.0,
                    "status": "FAILED",
                    "error_message": fb.get("error", ""),
                }
            )
    return record, events


def _tally(items: List[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for item in items:
        val = str(item.get(key) or "Unknown")
        counts[val] = counts.get(val, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def results_to_csv_bytes(processed_records: List[Dict[str, Any]]) -> bytes:
    """Serialize completed bulk ticket processing results cleanly as UTF-8 CSV bytes."""
    columns = [
        "ticket_id",
        "row_number",
        "customer_reference",
        "ticket_reference",
        "created_at_input",
        "original_message",
        "detected_language",
        "predicted_category",
        "category_model_score",
        "sentiment",
        "sentiment_model_score",
        "assigned_department",
        "suggested_priority",
        "human_review_status",
        "priority_reason",
        "inference_time_ms",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for rec in processed_records:
        writer.writerow(rec)
    return buf.getvalue().encode("utf-8")


def run_bulk_processing(
    spec: BulkCSVSpec,
    analyzer: TicketAnalyzer,
    store: SQLiteStore,
    batch_size: int = BULK_DEFAULT_BATCH_SIZE,
    translate_to_english: bool = False,
    routing_strategy: str = "Balanced",
    progress_callback: Optional[Callable[[BulkProgressSnapshot], None]] = None,
) -> BulkProcessingResult:
    """Execute batched ticket classification, sentiment, rules, and transactional persistence."""
    import time

    t_start = time.perf_counter()
    batch_id = store.create_bulk_batch(
        filename=spec.filename,
        file_hash=spec.file_hash,
        total_rows=spec.total_rows,
        batch_size=batch_size,
    )

    processed_records: List[Dict[str, Any]] = []
    failed_records: List[Dict[str, Any]] = []
    skipped_records: List[Dict[str, Any]] = []
    seen_hashes_in_run: set[str] = set()
    total_inference_ms = 0.0

    for chunk in iter_csv_batches(spec, batch_size=batch_size):
        chunk_hashes = [compute_row_idempotency_hash(spec.file_hash, r) for r in chunk]
        existing_map = store.find_processed_row_hashes(chunk_hashes)

        pending_rows: List[tuple[BulkInputRow, str, Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]] = []

        for row, row_hash in zip(chunk, chunk_hashes):
            if row_hash in existing_map or row_hash in seen_hashes_in_run:
                skipped_records.append(
                    {
                        "row_number": row.row_number,
                        "existing_ticket_id": existing_map.get(row_hash),
                        "customer_reference": row.customer_reference,
                        "ticket_reference": row.ticket_reference,
                        "created_at_input": row.created_at_raw,
                        "original_message": row.message,
                        "reason": "Already processed (duplicate upload retry or reference)",
                    }
                )
                continue

            if row.malformed_error:
                failed_records.append(
                    {
                        "row_number": row.row_number,
                        "customer_reference": row.customer_reference,
                        "ticket_reference": row.ticket_reference,
                        "created_at_input": row.created_at_raw,
                        "original_message": row.message,
                        "error": row.malformed_error,
                    }
                )
                continue

            try:
                cleaned = validate_ticket_message(row.message)
                created_at_sql: Optional[str] = None
                if row.created_at_raw:
                    parsed_dt = parse_utc_timestamp(row.created_at_raw)
                    if parsed_dt is None:
                        raise ValueError(f"Invalid creation date format: '{row.created_at_raw}'.")
                    created_at_sql = format_utc_timestamp(parsed_dt)

                analysis = analyzer.analyze(
                    cleaned,
                    translate_to_english=translate_to_english,
                    routing_strategy=routing_strategy,
                    include_explainability=False,
                )
                extra: Dict[str, Any] = {
                    "bulk_batch_id": batch_id,
                    "customer_reference": row.customer_reference,
                    "external_ticket_ref": row.ticket_reference,
                    "source_row_hash": row_hash,
                }
                if created_at_sql:
                    extra["created_at"] = created_at_sql

                record, events = build_ticket_storage_payload(analysis, extra=extra)
                summary_row = {
                    "row_number": row.row_number,
                    "customer_reference": row.customer_reference,
                    "ticket_reference": row.ticket_reference,
                    "created_at_input": row.created_at_raw,
                    "original_message": analysis.message,
                    "detected_language": analysis.language_name,
                    "predicted_category": analysis.predicted_category,
                    "category_model_score": round(float(analysis.category_model_score), 4),
                    "sentiment": analysis.predicted_sentiment,
                    "sentiment_model_score": round(float(analysis.sentiment_model_score), 4),
                    "assigned_department": analysis.assigned_department,
                    "suggested_priority": analysis.suggested_priority,
                    "human_review_status": analysis.human_review_status,
                    "priority_reason": analysis.priority_reason,
                    "inference_time_ms": round(float(analysis.inference_time_ms), 2),
                }
                pending_rows.append((row, row_hash, record, events, summary_row))
                seen_hashes_in_run.add(row_hash)
                total_inference_ms += float(analysis.inference_time_ms)
            except Exception as exc:
                store.log_inference_event(
                    ticket_id=None,
                    model_id=f"{CLASSIFIER_MODEL_ID} | {SENTIMENT_MODEL_ID}",
                    task="bulk-ticket-processing",
                    model_loading_time_ms=0.0,
                    inference_time_ms=0.0,
                    status="FAILED",
                    error_message=f"Row {row.row_number}: {exc}",
                )
                failed_records.append(
                    {
                        "row_number": row.row_number,
                        "customer_reference": row.customer_reference,
                        "ticket_reference": row.ticket_reference,
                        "created_at_input": row.created_at_raw,
                        "original_message": row.message,
                        "error": str(exc),
                    }
                )

        if pending_rows:
            db_records = [item[2] for item in pending_rows]
            db_events = [item[3] for item in pending_rows]
            try:
                inserted_ids = store.insert_tickets_batch(db_records, db_events)
                for (_, _, _, _, summary_row), tid in zip(pending_rows, inserted_ids):
                    summary_row["ticket_id"] = tid
                    processed_records.append(summary_row)
            except Exception as exc:
                # If DB batch transaction fails, isolate row-level failures accurately
                for row, _, _, _, _ in pending_rows:
                    failed_records.append(
                        {
                            "row_number": row.row_number,
                            "customer_reference": row.customer_reference,
                            "ticket_reference": row.ticket_reference,
                            "created_at_input": row.created_at_raw,
                            "original_message": row.message,
                            "error": f"Database batch transaction failed: {exc}",
                        }
                    )

        done_so_far = len(processed_records) + len(failed_records) + len(skipped_records)
        avg_ms = (total_inference_ms / len(processed_records)) if processed_records else 0.0
        if progress_callback:
            progress_callback(
                BulkProgressSnapshot(
                    total_rows=spec.total_rows,
                    processed_count=len(processed_records),
                    failed_count=len(failed_records),
                    skipped_count=len(skipped_records),
                    remaining_rows=max(0, spec.total_rows - done_so_far),
                    avg_inference_ms=avg_ms,
                )
            )

    final_avg = (total_inference_ms / len(processed_records)) if processed_records else 0.0
    store.finalize_bulk_batch(
        batch_id=batch_id,
        processed_count=len(processed_records),
        skipped_count=len(skipped_records),
        failed_count=len(failed_records),
        avg_inference_ms=final_avg,
    )

    total_elapsed = (time.perf_counter() - t_start) * 1000.0
    return BulkProcessingResult(
        batch_id=batch_id,
        filename=spec.filename,
        file_hash=spec.file_hash,
        total_rows=spec.total_rows,
        processed_count=len(processed_records),
        failed_count=len(failed_records),
        skipped_count=len(skipped_records),
        remaining_rows=0,
        avg_inference_ms=final_avg,
        total_elapsed_ms=total_elapsed,
        processed_records=processed_records,
        failed_records=failed_records,
        skipped_records=skipped_records,
        category_distribution=_tally(processed_records, "predicted_category"),
        department_distribution=_tally(processed_records, "assigned_department"),
        sentiment_distribution=_tally(processed_records, "sentiment"),
    )
