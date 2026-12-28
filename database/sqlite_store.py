"""SQLite persistence layer for Swapdel tickets, inference events, and HITL feedback."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config.settings import (
    DB_PATH,
    ESCALATION_STATUSES,
    MODEL_METADATA,
    PRIORITY_LEVELS,
    SLA_TARGET_HOURS,
)
from core.sla import compute_sla_deadline, format_utc_timestamp
from core.versioning import build_inference_config_snapshot, compute_config_hash


class SQLiteStore:
    """Manages SQLite schema, ticket persistence, inference logs, and human feedback."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path), timeout=15.0, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 15000")
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _ensure_column(
        conn: sqlite3.Connection, table: str, column: str, definition: str
    ) -> None:
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def init_db(self) -> None:
        """Create and migrate tickets, inference_events, and ticket_feedback tables."""
        with self._connect() as conn:
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
            except sqlite3.OperationalError:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_message TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    final_category TEXT NOT NULL DEFAULT '',
                    category_model_score REAL NOT NULL,
                    alternative_scores_json TEXT NOT NULL DEFAULT '[]',
                    sentiment TEXT NOT NULL,
                    sentiment_model_score REAL NOT NULL,
                    sentiment_scores_json TEXT NOT NULL DEFAULT '{}',
                    original_department TEXT NOT NULL DEFAULT '',
                    assigned_department TEXT NOT NULL,
                    original_priority TEXT NOT NULL DEFAULT '',
                    suggested_priority TEXT NOT NULL,
                    priority_reason TEXT NOT NULL,
                    urgency_signals_json TEXT NOT NULL DEFAULT '[]',
                    urgency_evidence_json TEXT NOT NULL DEFAULT '[]',
                    priority_basis TEXT NOT NULL DEFAULT '',
                    priority_confidence_note TEXT NOT NULL DEFAULT '',
                    priority_review_required INTEGER NOT NULL DEFAULT 0,
                    sla_target_hours REAL NOT NULL DEFAULT 24.0,
                    sla_deadline_at TIMESTAMP,
                    responded_at TIMESTAMP,
                    escalation_status TEXT NOT NULL DEFAULT 'None',
                    human_review_status TEXT NOT NULL,
                    review_reason TEXT NOT NULL DEFAULT '',
                    review_outcome TEXT NOT NULL DEFAULT 'PENDING',
                    reviewer_notes TEXT NOT NULL DEFAULT '',
                    reviewed_at TIMESTAMP,
                    ticket_status TEXT NOT NULL DEFAULT 'New',
                    detected_language TEXT NOT NULL DEFAULT 'en',
                    language_name TEXT NOT NULL DEFAULT 'English',
                    translated_message TEXT NOT NULL DEFAULT '',
                    translation_model_id TEXT NOT NULL DEFAULT '',
                    bulk_batch_id INTEGER,
                    customer_reference TEXT NOT NULL DEFAULT '',
                    external_ticket_ref TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    source_row_hash TEXT NOT NULL DEFAULT '',
                    model_ids TEXT NOT NULL,
                    model_revisions_json TEXT NOT NULL DEFAULT '{}',
                    inference_config_json TEXT NOT NULL DEFAULT '{}',
                    config_hash TEXT NOT NULL DEFAULT '',
                    model_loading_time_ms REAL NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER,
                    model_id TEXT NOT NULL,
                    model_revision TEXT NOT NULL DEFAULT '',
                    task TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'SUCCESS',
                    error_message TEXT NOT NULL DEFAULT '',
                    config_hash TEXT NOT NULL DEFAULT '',
                    config_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    model_loading_time_ms REAL NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ticket_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER NOT NULL,
                    original_category TEXT NOT NULL,
                    final_category TEXT NOT NULL,
                    category_model_score REAL NOT NULL,
                    original_sentiment TEXT NOT NULL,
                    original_department TEXT NOT NULL,
                    final_department TEXT NOT NULL,
                    original_priority TEXT NOT NULL,
                    final_priority TEXT NOT NULL,
                    reviewer_notes TEXT NOT NULL DEFAULT '',
                    review_outcome TEXT NOT NULL,
                    reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (id)
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ticket_embeddings (
                    ticket_id INTEGER PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    category TEXT NOT NULL,
                    raw_content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    excerpt TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (doc_id) REFERENCES kb_documents (id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sla_settings (
                    priority TEXT PRIMARY KEY,
                    target_hours REAL NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            for prio, hours in SLA_TARGET_HOURS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO sla_settings (priority, target_hours) VALUES (?, ?)",
                    (prio, float(hours)),
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bulk_batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    total_rows INTEGER NOT NULL,
                    processed_count INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    avg_inference_ms REAL NOT NULL DEFAULT 0.0,
                    batch_size INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bulk_jobs (
                    job_id TEXT PRIMARY KEY,
                    batch_id INTEGER,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Queued',
                    total_rows INTEGER NOT NULL,
                    processed_count INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    remaining_rows INTEGER NOT NULL,
                    avg_inference_ms REAL NOT NULL DEFAULT 0.0,
                    batch_size INTEGER NOT NULL,
                    translate_to_english INTEGER NOT NULL DEFAULT 0,
                    routing_strategy TEXT NOT NULL DEFAULT 'Balanced',
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    started_at TIMESTAMP,
                    completed_at TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bulk_job_rows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    row_number INTEGER NOT NULL,
                    raw_message TEXT NOT NULL DEFAULT '',
                    customer_reference TEXT NOT NULL DEFAULT '',
                    external_ticket_ref TEXT NOT NULL DEFAULT '',
                    created_at_input TEXT NOT NULL DEFAULT '',
                    source_row_hash TEXT NOT NULL,
                    malformed_error TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    ticket_id INTEGER,
                    error_message TEXT NOT NULL DEFAULT '',
                    retry_attempts INTEGER NOT NULL DEFAULT 0,
                    inference_time_ms REAL NOT NULL DEFAULT 0.0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (job_id, row_number),
                    FOREIGN KEY (job_id) REFERENCES bulk_jobs (job_id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_bulk_job_rows_job_status "
                "ON bulk_job_rows (job_id, status)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS webhook_deliveries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER,
                    event_type TEXT NOT NULL,
                    target_url TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    http_status INTEGER,
                    error_message TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_key TEXT NOT NULL,
                    version_label TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    requested_revision TEXT NOT NULL DEFAULT 'main',
                    resolved_revision TEXT NOT NULL DEFAULT '',
                    task TEXT NOT NULL,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    config_hash TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'CANDIDATE',
                    approved_by TEXT NOT NULL DEFAULT '',
                    approval_note TEXT NOT NULL DEFAULT '',
                    regression_report_id INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    activated_at TIMESTAMP,
                    retired_at TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS regression_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    baseline_label TEXT NOT NULL,
                    baseline_model_id TEXT NOT NULL,
                    baseline_revision TEXT NOT NULL,
                    baseline_config_hash TEXT NOT NULL,
                    candidate_label TEXT NOT NULL,
                    candidate_model_id TEXT NOT NULL,
                    candidate_revision TEXT NOT NULL,
                    candidate_config_hash TEXT NOT NULL,
                    accuracy_delta REAL NOT NULL,
                    macro_f1_delta REAL NOT NULL,
                    latency_delta_ms REAL NOT NULL,
                    has_regression INTEGER NOT NULL DEFAULT 0,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    verdict TEXT NOT NULL,
                    report_markdown TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            # Safe migrations for pre-Phase-5 / pre-Phase-12 databases
            self._ensure_column(
                conn, "tickets", "alternative_scores_json", "TEXT NOT NULL DEFAULT '[]'"
            )
            self._ensure_column(
                conn, "tickets", "sentiment_scores_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column(conn, "tickets", "review_reason", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "tickets", "final_category", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(
                conn, "tickets", "original_department", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(conn, "tickets", "original_priority", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(
                conn, "tickets", "review_outcome", "TEXT NOT NULL DEFAULT 'PENDING'"
            )
            self._ensure_column(conn, "tickets", "reviewer_notes", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "tickets", "reviewed_at", "TIMESTAMP")
            self._ensure_column(
                conn, "tickets", "duplicate_status", "TEXT NOT NULL DEFAULT 'UNCHECKED'"
            )
            self._ensure_column(conn, "tickets", "duplicate_of_ticket_id", "INTEGER")
            self._ensure_column(
                conn, "tickets", "detected_language", "TEXT NOT NULL DEFAULT 'en'"
            )
            self._ensure_column(
                conn, "tickets", "language_name", "TEXT NOT NULL DEFAULT 'English'"
            )
            self._ensure_column(
                conn, "tickets", "translated_message", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "translation_model_id", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "urgency_signals_json", "TEXT NOT NULL DEFAULT '[]'"
            )
            self._ensure_column(
                conn, "tickets", "urgency_evidence_json", "TEXT NOT NULL DEFAULT '[]'"
            )
            self._ensure_column(
                conn, "tickets", "priority_basis", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "priority_confidence_note", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "priority_review_required", "INTEGER NOT NULL DEFAULT 0"
            )
            self._ensure_column(
                conn, "tickets", "sla_target_hours", "REAL NOT NULL DEFAULT 24.0"
            )
            self._ensure_column(conn, "tickets", "sla_deadline_at", "TIMESTAMP")
            self._ensure_column(conn, "tickets", "responded_at", "TIMESTAMP")
            self._ensure_column(
                conn, "tickets", "escalation_status", "TEXT NOT NULL DEFAULT 'None'"
            )
            self._ensure_column(conn, "tickets", "bulk_batch_id", "INTEGER")
            self._ensure_column(
                conn, "tickets", "customer_reference", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "external_ticket_ref", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "metadata_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column(
                conn, "tickets", "source_row_hash", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "model_revisions_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column(
                conn, "tickets", "inference_config_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column(
                conn, "tickets", "config_hash", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "tickets", "explainability_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column(
                conn, "tickets", "routing_strategy", "TEXT NOT NULL DEFAULT 'Balanced'"
            )
            self._ensure_column(
                conn, "tickets", "routing_decisions_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tickets_source_row_hash ON tickets (source_row_hash)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS routing_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER,
                    task TEXT NOT NULL,
                    language_code TEXT NOT NULL DEFAULT 'en',
                    routing_strategy TEXT NOT NULL DEFAULT 'Balanced',
                    preferred_model_id TEXT NOT NULL,
                    selected_model_id TEXT NOT NULL,
                    selected_model_key TEXT NOT NULL DEFAULT '',
                    alternative_models_json TEXT NOT NULL DEFAULT '[]',
                    selection_reason TEXT NOT NULL DEFAULT '',
                    hardware_device TEXT NOT NULL DEFAULT 'cpu',
                    available_ram_mb REAL,
                    fallback_triggered INTEGER NOT NULL DEFAULT 0,
                    fallback_events_json TEXT NOT NULL DEFAULT '[]',
                    inference_time_ms REAL NOT NULL DEFAULT 0.0,
                    load_time_ms REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'SUCCESS',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_routing_events_ticket_id "
                "ON routing_events (ticket_id, id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ticket_audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    previous_state_json TEXT NOT NULL DEFAULT '{}',
                    new_state_json TEXT NOT NULL DEFAULT '{}',
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (ticket_id) REFERENCES tickets (id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ticket_audit_ticket_id "
                "ON ticket_audit_events (ticket_id, id)"
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_ticket_audit_no_update
                BEFORE UPDATE ON ticket_audit_events
                BEGIN
                    SELECT RAISE(ABORT, 'Audit trail events are append-only and cannot be modified.');
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_ticket_audit_no_delete
                BEFORE DELETE ON ticket_audit_events
                BEGIN
                    SELECT RAISE(ABORT, 'Audit trail events are append-only and cannot be deleted.');
                END
                """
            )
            self._ensure_column(
                conn, "inference_events", "status", "TEXT NOT NULL DEFAULT 'SUCCESS'"
            )
            self._ensure_column(
                conn, "bulk_jobs", "routing_strategy", "TEXT NOT NULL DEFAULT 'Balanced'"
            )
            self._ensure_column(
                conn, "inference_events", "error_message", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "inference_events", "model_revision", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "inference_events", "config_hash", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                conn, "inference_events", "config_snapshot_json", "TEXT NOT NULL DEFAULT '{}'"
            )

            # Seed initial ACTIVE version entry per production role if none exists yet
            base_snap, _ = build_inference_config_snapshot()
            for role_key, meta in MODEL_METADATA.items():
                existing = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM model_versions WHERE model_key = ?",
                    (role_key,),
                ).fetchone()
                if existing and int(existing["cnt"]) == 0:
                    ver_cfg = {
                        "uncertain_score_threshold": base_snap["uncertain_score_threshold"],
                        "review_score_threshold": base_snap["review_score_threshold"],
                        "review_margin_threshold": base_snap["review_margin_threshold"],
                        "hypothesis_template": base_snap["hypothesis_template"],
                        "model_id": meta["model_id"],
                        "revision": meta.get("revision", "main"),
                    }
                    conn.execute(
                        """
                        INSERT INTO model_versions (
                            model_key, version_label, model_id, requested_revision,
                            resolved_revision, task, config_json, config_hash,
                            status, approved_by, approval_note, activated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', 'system-default', 'Initial baseline production version', CURRENT_TIMESTAMP)
                        """,
                        (
                            role_key,
                            meta.get("version_label", "v1.0"),
                            meta["model_id"],
                            meta.get("revision", "main"),
                            meta.get("revision", "main"),
                            meta["task"],
                            json.dumps(ver_cfg, sort_keys=True),
                            compute_config_hash(ver_cfg),
                        ),
                    )

            # Backfill original AI columns on older rows without overwriting predicted_category
            conn.execute(
                """
                UPDATE tickets
                SET final_category = CASE WHEN final_category = '' THEN predicted_category ELSE final_category END,
                    original_department = CASE WHEN original_department = '' THEN assigned_department ELSE original_department END,
                    original_priority = CASE WHEN original_priority = '' THEN suggested_priority ELSE original_priority END
                """
            )
            # Backfill baseline creation audit entries only for pre-migration legacy tickets
            legacy_rows = conn.execute(
                """
                SELECT * FROM tickets
                WHERE id NOT IN (SELECT DISTINCT ticket_id FROM ticket_audit_events)
                ORDER BY id ASC
                """
            ).fetchall()
            for row in legacy_rows:
                row_dict = dict(row)
                legacy_record = {
                    **row_dict,
                    "alternative_scores": json.loads(row_dict.get("alternative_scores_json") or "[]"),
                    "model_ids": json.loads(row_dict.get("model_ids") or "{}"),
                    "model_revisions": json.loads(row_dict.get("model_revisions_json") or "{}"),
                    "explainability": json.loads(row_dict.get("explainability_json") or "{}"),
                }
                self._insert_creation_audit_events(
                    conn,
                    ticket_id=int(row_dict["id"]),
                    record=legacy_record,
                    created_at_str=str(row_dict["created_at"]),
                )
            conn.commit()

    def get_sla_targets(self) -> Dict[str, float]:
        """Return persisted configurable SLA response-time targets in hours."""
        targets = dict(SLA_TARGET_HOURS)
        with self._connect() as conn:
            rows = conn.execute("SELECT priority, target_hours FROM sla_settings").fetchall()
            for r in rows:
                if r["priority"] in targets and float(r["target_hours"]) > 0:
                    targets[r["priority"]] = float(r["target_hours"])
        return targets

    def set_sla_targets(self, new_targets: Dict[str, float]) -> Dict[str, float]:
        """Update SLA response-time targets and refresh open unresponded ticket deadlines."""
        current = self.get_sla_targets()
        updated: Dict[str, float] = {}
        for prio in PRIORITY_LEVELS:
            val = float(new_targets.get(prio, current[prio]))
            if val <= 0:
                raise ValueError(f"SLA target for {prio} must be greater than 0 hours.")
            updated[prio] = round(val, 2)

        with self._connect() as conn:
            for prio, hours in updated.items():
                conn.execute(
                    """
                    INSERT INTO sla_settings (priority, target_hours, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(priority) DO UPDATE SET
                        target_hours = excluded.target_hours,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (prio, hours),
                )
            open_rows = conn.execute(
                "SELECT id, created_at, suggested_priority FROM tickets WHERE ticket_status = 'New' AND responded_at IS NULL"
            ).fetchall()
            for row in open_rows:
                deadline_str, tgt_hours = compute_sla_deadline(
                    row["created_at"], row["suggested_priority"], sla_targets=updated
                )
                conn.execute(
                    "UPDATE tickets SET sla_target_hours = ?, sla_deadline_at = ? WHERE id = ?",
                    (tgt_hours, deadline_str, int(row["id"])),
                )
            conn.commit()
        return updated

    @staticmethod
    def _insert_creation_audit_events(
        conn: sqlite3.Connection,
        ticket_id: int,
        record: Dict[str, Any],
        created_at_str: str,
    ) -> None:
        """Append immutable creation, AI prediction, and initial routing audit records."""
        model_ids = record.get("model_ids") or {}
        if isinstance(model_ids, str):
            model_ids = json.loads(model_ids or "{}")
        orig_dept = record.get("original_department") or record["assigned_department"]
        orig_prio = record.get("original_priority") or record["suggested_priority"]
        expl = record.get("explainability") or {}

        intake_actor = record.get("created_by_actor") or (
            "system:bulk_job"
            if record.get("bulk_batch_id")
            else (
                "system:rest_api"
                if (record.get("external_ticket_ref") or record.get("metadata"))
                else "system:ticket_intake"
            )
        )
        clf_actor = f"model:{model_ids.get('classification', 'unknown')}"
        entries = [
            (
                ticket_id,
                "ticket_created",
                intake_actor,
                "Ticket created and stored in SQLite",
                json.dumps({}),
                json.dumps(
                    {
                        "ticket_status": record.get("ticket_status", "New"),
                        "detected_language": record.get("detected_language", "en"),
                        "external_ticket_ref": record.get("external_ticket_ref", ""),
                        "bulk_batch_id": record.get("bulk_batch_id"),
                    }
                ),
                json.dumps({"message_length": len(str(record.get("original_message", "")))}),
                created_at_str,
            ),
            (
                ticket_id,
                "ai_prediction_recorded",
                clf_actor,
                "Initial AI category and sentiment prediction recorded (immutable)",
                json.dumps({}),
                json.dumps(
                    {
                        "predicted_category": record["predicted_category"],
                        "category_model_score": round(float(record["category_model_score"]), 4),
                        "alternative_scores": record.get("alternative_scores", []),
                        "sentiment": record["sentiment"],
                        "sentiment_model_score": round(float(record["sentiment_model_score"]), 4),
                        "model_ids": model_ids,
                        "model_revisions": record.get("model_revisions", {}),
                        "config_hash": record.get("config_hash", ""),
                    }
                ),
                json.dumps(
                    {
                        "explainability_status": expl.get("attribution_status", ""),
                        "supporting_spans_count": len(expl.get("supporting_spans", [])),
                        "routing_strategy": record.get("routing_strategy", "Balanced"),
                        "routing_decisions": record.get("routing_decisions", {}),
                    }
                ),
                created_at_str,
            ),
            (
                ticket_id,
                "department_assigned",
                "system:business_rules",
                f"Initial routing assigned to {orig_dept} ({orig_prio} priority)",
                json.dumps({}),
                json.dumps(
                    {
                        "assigned_department": orig_dept,
                        "suggested_priority": orig_prio,
                        "priority_reason": record.get("priority_reason", ""),
                        "human_review_status": record.get("human_review_status", ""),
                        "review_reason": record.get("review_reason", ""),
                        "sla_target_hours": record.get("sla_target_hours"),
                        "sla_deadline_at": record.get("sla_deadline_at"),
                    }
                ),
                json.dumps({}),
                created_at_str,
            ),
        ]
        conn.executemany(
            """
            INSERT INTO ticket_audit_events (
                ticket_id, event_type, actor, summary,
                previous_state_json, new_state_json, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            entries,
        )

    def _insert_ticket_row(
        self,
        conn: sqlite3.Connection,
        record: Dict[str, Any],
        sla_targets: Dict[str, float],
    ) -> int:
        created_at_str = record.get("created_at") or format_utc_timestamp(
            datetime.now(timezone.utc)
        )
        priority = record["suggested_priority"]
        default_deadline, default_hours = compute_sla_deadline(
            created_at_str, priority, sla_targets=sla_targets
        )
        sla_target_hours = float(record.get("sla_target_hours") or default_hours)
        sla_deadline_at = record.get("sla_deadline_at") or default_deadline
        esc_status = record.get(
            "escalation_status", "Recommended" if priority == "Critical" else "None"
        )
        if esc_status not in ESCALATION_STATUSES:
            esc_status = "None"

        cur = conn.execute(
            """
            INSERT INTO tickets (
                original_message, predicted_category, final_category,
                category_model_score, alternative_scores_json,
                sentiment, sentiment_model_score, sentiment_scores_json,
                original_department, assigned_department,
                original_priority, suggested_priority, priority_reason,
                urgency_signals_json, urgency_evidence_json,
                priority_basis, priority_confidence_note, priority_review_required,
                sla_target_hours, sla_deadline_at, responded_at, escalation_status,
                human_review_status, review_reason, review_outcome,
                ticket_status, detected_language, language_name,
                translated_message, translation_model_id,
                bulk_batch_id, customer_reference, external_ticket_ref, metadata_json, source_row_hash,
                model_ids, model_revisions_json, inference_config_json, config_hash, explainability_json,
                routing_strategy, routing_decisions_json,
                model_loading_time_ms, inference_time_ms,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["original_message"],
                record["predicted_category"],
                record.get("final_category", record["predicted_category"]),
                float(record["category_model_score"]),
                json.dumps(record.get("alternative_scores", [])),
                record["sentiment"],
                float(record["sentiment_model_score"]),
                json.dumps(record.get("sentiment_scores", {})),
                record.get("original_department", record["assigned_department"]),
                record["assigned_department"],
                record.get("original_priority", priority),
                priority,
                record["priority_reason"],
                json.dumps(record.get("urgency_signals", [])),
                json.dumps(record.get("urgency_evidence", [])),
                record.get("priority_basis", ""),
                record.get("priority_confidence_note", ""),
                1 if record.get("priority_review_required") else 0,
                sla_target_hours,
                sla_deadline_at,
                record.get("responded_at"),
                esc_status,
                record["human_review_status"],
                record.get("review_reason", ""),
                record.get("review_outcome", "PENDING"),
                record.get("ticket_status", "New"),
                record.get("detected_language", "en"),
                record.get("language_name", "English"),
                record.get("translated_message", ""),
                record.get("translation_model_id", ""),
                record.get("bulk_batch_id"),
                record.get("customer_reference", ""),
                record.get("external_ticket_ref", ""),
                json.dumps(record.get("metadata", {})),
                record.get("source_row_hash", ""),
                json.dumps(record["model_ids"]),
                json.dumps(record.get("model_revisions", {})),
                json.dumps(record.get("inference_config", {})),
                record.get("config_hash", ""),
                json.dumps(record.get("explainability", {})),
                record.get("routing_strategy", "Balanced"),
                json.dumps(record.get("routing_decisions", {})),
                float(record["model_loading_time_ms"]),
                float(record["inference_time_ms"]),
                created_at_str,
            ),
        )
        ticket_id = int(cur.lastrowid)
        enriched = {
            **record,
            "sla_target_hours": sla_target_hours,
            "sla_deadline_at": sla_deadline_at,
        }
        self._insert_creation_audit_events(conn, ticket_id, enriched, created_at_str)
        self._insert_routing_events_locked(conn, ticket_id, record)
        return ticket_id

    @staticmethod
    def _insert_routing_events_locked(
        conn: sqlite3.Connection, ticket_id: int, record: Dict[str, Any]
    ) -> None:
        """Persist task-level routing selections and fallbacks inside the ticket transaction."""
        decisions = record.get("routing_decisions") or {}
        if not isinstance(decisions, dict):
            return
        for role, dec in decisions.items():
            if not isinstance(dec, dict) or not dec.get("selected_model_id"):
                continue
            hw = dec.get("hardware") or {}
            conn.execute(
                """
                INSERT INTO routing_events (
                    ticket_id, task, language_code, routing_strategy,
                    preferred_model_id, selected_model_id, selected_model_key,
                    alternative_models_json, selection_reason, hardware_device,
                    available_ram_mb, fallback_triggered, fallback_events_json,
                    inference_time_ms, load_time_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'SUCCESS')
                """,
                (
                    ticket_id,
                    str(dec.get("task") or role),
                    str(dec.get("language_code") or record.get("detected_language", "en")),
                    str(dec.get("routing_strategy") or record.get("routing_strategy", "Balanced")),
                    str(dec.get("preferred_model_id") or dec["selected_model_id"]),
                    str(dec["selected_model_id"]),
                    str(dec.get("selected_model_key") or ""),
                    json.dumps(dec.get("alternative_models", [])),
                    str(dec.get("selection_reason") or ""),
                    str(hw.get("preferred_device") or "cpu"),
                    float(hw["available_ram_mb"]) if hw.get("available_ram_mb") is not None else None,
                    1 if dec.get("fallback_triggered") else 0,
                    json.dumps(dec.get("fallback_events", [])),
                    float(dec.get("inference_time_ms") or 0.0),
                    float(dec.get("load_time_ms") or 0.0),
                ),
            )

    def insert_ticket(self, record: Dict[str, Any]) -> int:
        """Insert a new ticket preserving immutable original AI predictions and SLA targets."""
        sla_targets = self.get_sla_targets()
        with self._connect() as conn:
            ticket_id = self._insert_ticket_row(conn, record, sla_targets)
            conn.commit()
            return ticket_id

    def insert_tickets_batch(
        self,
        records: List[Dict[str, Any]],
        event_groups: List[List[Dict[str, Any]]],
    ) -> List[int]:
        """Insert a batch of tickets and inference logs atomically in one transaction."""
        if not records:
            return []
        sla_targets = self.get_sla_targets()
        inserted_ids: List[int] = []
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for record, events in zip(records, event_groups):
                    ticket_id = self._insert_ticket_row(conn, record, sla_targets)
                    inserted_ids.append(ticket_id)
                    for ev in events:
                        conn.execute(
                            """
                            INSERT INTO inference_events (
                                ticket_id, model_id, model_revision, task, status, error_message,
                                config_hash, config_snapshot_json,
                                model_loading_time_ms, inference_time_ms
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                ticket_id,
                                ev["model_id"],
                                ev.get("model_revision", ""),
                                ev["task"],
                                ev.get("status", "SUCCESS"),
                                ev.get("error_message", ""),
                                ev.get("config_hash", ""),
                                json.dumps(ev.get("config_snapshot", {})),
                                float(ev["model_loading_time_ms"]),
                                float(ev["inference_time_ms"]),
                            ),
                        )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return inserted_ids

    def find_processed_row_hashes(self, row_hashes: List[str]) -> Dict[str, int]:
        """Return existing {source_row_hash: ticket_id} matches for upload retry deduplication."""
        clean = [h for h in row_hashes if h]
        if not clean:
            return {}
        found: Dict[str, int] = {}
        with self._connect() as conn:
            # Query in bounded chunks to stay well below SQLite's variable limit
            for start in range(0, len(clean), 400):
                chunk = clean[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT source_row_hash, MIN(id) AS ticket_id FROM tickets "
                    f"WHERE source_row_hash IN ({placeholders}) GROUP BY source_row_hash",
                    chunk,
                ).fetchall()
                for row in rows:
                    found[row["source_row_hash"]] = int(row["ticket_id"])
        return found

    def create_bulk_batch(
        self, filename: str, file_hash: str, total_rows: int, batch_size: int
    ) -> int:
        """Create a bulk import audit record and return its batch ID."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO bulk_batches (filename, file_hash, total_rows, batch_size)
                VALUES (?, ?, ?, ?)
                """,
                (filename, file_hash, int(total_rows), int(batch_size)),
            )
            conn.commit()
            return int(cur.lastrowid)

    def finalize_bulk_batch(
        self,
        batch_id: int,
        processed_count: int,
        skipped_count: int,
        failed_count: int,
        avg_inference_ms: float,
    ) -> None:
        """Update final measured counters for a completed bulk batch run."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE bulk_batches
                SET processed_count = ?, skipped_count = ?, failed_count = ?, avg_inference_ms = ?
                WHERE id = ?
                """,
                (
                    int(processed_count),
                    int(skipped_count),
                    int(failed_count),
                    float(avg_inference_ms),
                    int(batch_id),
                ),
            )
            conn.commit()

    def list_bulk_batches(self, limit: int = 25) -> List[Dict[str, Any]]:
        """List recent bulk processing runs ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bulk_batches ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Background Bulk Job Queue Persistence ---

    @staticmethod
    def _recompute_bulk_job_metrics(conn: sqlite3.Connection, job_id: str) -> Dict[str, Any]:
        """Recompute job counters strictly from persisted row outcomes inside a transaction."""
        agg = conn.execute(
            """
            SELECT
                SUM(CASE WHEN status = 'PROCESSED' THEN 1 ELSE 0 END) AS processed_count,
                SUM(CASE WHEN status = 'SKIPPED' THEN 1 ELSE 0 END) AS skipped_count,
                SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) AS failed_count,
                SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END) AS remaining_rows,
                AVG(CASE WHEN status = 'PROCESSED' THEN inference_time_ms END) AS avg_inf_ms
            FROM bulk_job_rows
            WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()
        processed = int((agg["processed_count"] if agg else 0) or 0)
        skipped = int((agg["skipped_count"] if agg else 0) or 0)
        failed = int((agg["failed_count"] if agg else 0) or 0)
        remaining = int((agg["remaining_rows"] if agg else 0) or 0)
        avg_ms = round(float(agg["avg_inf_ms"] or 0.0), 2) if agg else 0.0

        conn.execute(
            """
            UPDATE bulk_jobs
            SET processed_count = ?, skipped_count = ?, failed_count = ?,
                remaining_rows = ?, avg_inference_ms = ?, updated_at = CURRENT_TIMESTAMP
            WHERE job_id = ?
            """,
            (processed, skipped, failed, remaining, avg_ms, job_id),
        )
        job_row = conn.execute(
            "SELECT * FROM bulk_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if job_row and job_row["batch_id"] is not None:
            conn.execute(
                """
                UPDATE bulk_batches
                SET processed_count = ?, skipped_count = ?, failed_count = ?, avg_inference_ms = ?
                WHERE id = ?
                """,
                (processed, skipped, failed, avg_ms, int(job_row["batch_id"])),
            )
        return dict(job_row) if job_row else {}

    def create_bulk_job_with_rows(
        self,
        job_id: str,
        filename: str,
        file_hash: str,
        total_rows: int,
        batch_size: int,
        translate_to_english: bool,
        rows: List[Dict[str, Any]],
        routing_strategy: str = "Balanced",
    ) -> Dict[str, Any]:
        """Persist a queued background bulk job, linked audit batch, and parsed rows atomically."""
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                batch_cur = conn.execute(
                    """
                    INSERT INTO bulk_batches (filename, file_hash, total_rows, batch_size)
                    VALUES (?, ?, ?, ?)
                    """,
                    (filename, file_hash, int(total_rows), int(batch_size)),
                )
                batch_id = int(batch_cur.lastrowid)
                conn.execute(
                    """
                    INSERT INTO bulk_jobs (
                        job_id, batch_id, filename, file_hash, status, total_rows,
                        remaining_rows, batch_size, translate_to_english, routing_strategy
                    ) VALUES (?, ?, ?, ?, 'Queued', ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        batch_id,
                        filename,
                        file_hash,
                        int(total_rows),
                        int(total_rows),
                        int(batch_size),
                        1 if translate_to_english else 0,
                        routing_strategy,
                    ),
                )
                conn.executemany(
                    """
                    INSERT INTO bulk_job_rows (
                        job_id, row_number, raw_message, customer_reference,
                        external_ticket_ref, created_at_input, source_row_hash,
                        malformed_error, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                    """,
                    [
                        (
                            job_id,
                            int(r["row_number"]),
                            r.get("raw_message", ""),
                            r.get("customer_reference", ""),
                            r.get("external_ticket_ref", ""),
                            r.get("created_at_input", ""),
                            r["source_row_hash"],
                            r.get("malformed_error", ""),
                        )
                        for r in rows
                    ],
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            created = conn.execute(
                "SELECT * FROM bulk_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return dict(created)

    def get_bulk_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single bulk job record by job_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM bulk_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_bulk_jobs(
        self, limit: int = 25, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List bulk background jobs newest-first with optional status filtering."""
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM bulk_jobs WHERE status = ? ORDER BY rowid DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM bulk_jobs ORDER BY rowid DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_bulk_job_rows(
        self, job_id: str, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List job rows ordered by row_number, enriched with ticket predictions when available."""
        clauses = ["r.job_id = ?"]
        params: List[Any] = [job_id]
        if status:
            clauses.append("r.status = ?")
            params.append(status)
        where_sql = " AND ".join(clauses)
        query = f"""
            SELECT r.*,
                   t.predicted_category,
                   t.category_model_score,
                   t.sentiment,
                   t.sentiment_model_score,
                   t.assigned_department,
                   t.suggested_priority,
                   t.priority_reason,
                   t.human_review_status,
                   t.sla_target_hours,
                   t.sla_deadline_at,
                   t.responded_at,
                   t.escalation_status,
                   t.detected_language,
                   t.language_name,
                   t.translated_message
            FROM bulk_job_rows r
            LEFT JOIN tickets t ON t.id = r.ticket_id
            WHERE {where_sql}
            ORDER BY r.row_number ASC
        """
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def mark_bulk_job_running(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Transition a queued bulk job into Running unless already cancelled/finished."""
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE bulk_jobs
                SET status = 'Running',
                    started_at = COALESCE(started_at, CURRENT_TIMESTAMP),
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND status = 'Queued' AND cancel_requested = 0
                """,
                (job_id,),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM bulk_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return dict(row) if row else None

    def commit_bulk_job_chunk(
        self,
        job_id: str,
        records: List[Dict[str, Any]],
        event_groups: List[List[Dict[str, Any]]],
        ticket_row_numbers: List[int],
        row_updates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Atomically insert succeeded tickets, update row statuses, and refresh job counters."""
        sla_targets = self.get_sla_targets()
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row_to_ticket_id: Dict[int, int] = {}
                skipped_row_numbers: Dict[int, int] = {}
                for row_num, record, events in zip(
                    ticket_row_numbers, records, event_groups
                ):
                    r_hash = record.get("source_row_hash", "")
                    if r_hash:
                        existing = conn.execute(
                            "SELECT id FROM tickets WHERE source_row_hash = ? LIMIT 1",
                            (r_hash,),
                        ).fetchone()
                        if existing:
                            skipped_row_numbers[int(row_num)] = int(existing["id"])
                            continue
                    ticket_id = self._insert_ticket_row(conn, record, sla_targets)
                    row_to_ticket_id[int(row_num)] = ticket_id
                    for ev in events:
                        conn.execute(
                            """
                            INSERT INTO inference_events (
                                ticket_id, model_id, model_revision, task, status, error_message,
                                config_hash, config_snapshot_json,
                                model_loading_time_ms, inference_time_ms
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                ticket_id,
                                ev["model_id"],
                                ev.get("model_revision", ""),
                                ev["task"],
                                ev.get("status", "SUCCESS"),
                                ev.get("error_message", ""),
                                ev.get("config_hash", ""),
                                json.dumps(ev.get("config_snapshot", {})),
                                float(ev["model_loading_time_ms"]),
                                float(ev["inference_time_ms"]),
                            ),
                        )

                for upd in row_updates:
                    rnum = int(upd["row_number"])
                    if rnum in skipped_row_numbers:
                        status_val = "SKIPPED"
                        t_id = skipped_row_numbers[rnum]
                        err_val = "Already processed (duplicate upload retry or reference)."
                        attempt_delta = 0
                        inf_val = 0.0
                    else:
                        status_val = upd["status"]
                        t_id = upd.get("ticket_id") or row_to_ticket_id.get(rnum)
                        err_val = upd.get("error_message", "")
                        attempt_delta = int(upd.get("attempt_delta", 1))
                        inf_val = float(upd.get("inference_time_ms", 0.0))
                    conn.execute(
                        """
                        UPDATE bulk_job_rows
                        SET status = ?,
                            ticket_id = COALESCE(?, ticket_id),
                            error_message = ?,
                            retry_attempts = retry_attempts + ?,
                            inference_time_ms = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ? AND row_number = ?
                        """,
                        (
                            status_val,
                            int(t_id) if t_id is not None else None,
                            err_val,
                            attempt_delta,
                            inf_val,
                            job_id,
                            rnum,
                        ),
                    )

                job_snapshot = self._recompute_bulk_job_metrics(conn, job_id)
                conn.commit()
                return job_snapshot
            except Exception:
                conn.rollback()
                raise

    def finalize_bulk_job(
        self, job_id: str, status: str, error_message: str = ""
    ) -> Optional[Dict[str, Any]]:
        """Finalize a bulk job's terminal state and persist consistent counts."""
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if status == "Cancelled":
                    conn.execute(
                        """
                        UPDATE bulk_job_rows
                        SET status = 'CANCELLED',
                            error_message = 'Cancelled before processing.',
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ? AND status = 'PENDING'
                        """,
                        (job_id,),
                    )
                conn.execute(
                    """
                    UPDATE bulk_jobs
                    SET status = ?,
                        error_message = ?,
                        completed_at = CURRENT_TIMESTAMP,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE job_id = ?
                    """,
                    (status, error_message, job_id),
                )
                snapshot = self._recompute_bulk_job_metrics(conn, job_id)
                conn.commit()
                return snapshot
            except Exception:
                conn.rollback()
                raise

    def request_bulk_job_cancel(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Request cooperative cancellation; immediately cancels queued jobs."""
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM bulk_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if not row:
                    conn.rollback()
                    return None
                if row["status"] in ("Completed", "Failed", "Cancelled"):
                    conn.rollback()
                    return dict(row)

                conn.execute(
                    """
                    UPDATE bulk_jobs
                    SET cancel_requested = 1, updated_at = CURRENT_TIMESTAMP
                    WHERE job_id = ?
                    """,
                    (job_id,),
                )
                if row["status"] == "Queued":
                    conn.execute(
                        """
                        UPDATE bulk_job_rows
                        SET status = 'CANCELLED',
                            error_message = 'Cancelled while queued.',
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ? AND status = 'PENDING'
                        """,
                        (job_id,),
                    )
                    conn.execute(
                        """
                        UPDATE bulk_jobs
                        SET status = 'Cancelled',
                            error_message = 'Cancelled while queued.',
                            completed_at = CURRENT_TIMESTAMP,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ?
                        """,
                        (job_id,),
                    )
                snapshot = self._recompute_bulk_job_metrics(conn, job_id)
                conn.commit()
                return snapshot
            except Exception:
                conn.rollback()
                raise

    def reset_bulk_job_failed_rows(self, job_id: str) -> Dict[str, Any]:
        """Reset only FAILED/CANCELLED rows back to PENDING while keeping succeeded rows intact."""
        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                job_row = conn.execute(
                    "SELECT * FROM bulk_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if not job_row:
                    raise KeyError(f"Bulk job '{job_id}' not found.")
                if job_row["status"] in ("Queued", "Running"):
                    raise ValueError(
                        f"Cannot retry job '{job_id}' while status is '{job_row['status']}'."
                    )

                retryable = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM bulk_job_rows
                    WHERE job_id = ? AND status IN ('FAILED', 'CANCELLED')
                    """,
                    (job_id,),
                ).fetchone()
                if not retryable or int(retryable["cnt"]) == 0:
                    raise ValueError(
                        f"Job '{job_id}' has no failed or cancelled rows to retry."
                    )

                conn.execute(
                    """
                    UPDATE bulk_job_rows
                    SET status = 'PENDING', error_message = '', updated_at = CURRENT_TIMESTAMP
                    WHERE job_id = ? AND status IN ('FAILED', 'CANCELLED')
                    """,
                    (job_id,),
                )
                conn.execute(
                    """
                    UPDATE bulk_jobs
                    SET status = 'Queued',
                        cancel_requested = 0,
                        retry_count = retry_count + 1,
                        error_message = '',
                        completed_at = NULL,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE job_id = ?
                    """,
                    (job_id,),
                )
                snapshot = self._recompute_bulk_job_metrics(conn, job_id)
                conn.commit()
                return snapshot
            except Exception:
                conn.rollback()
                raise

    def recover_interrupted_bulk_jobs(
        self, active_job_ids: Optional[List[str]] = None
    ) -> int:
        """Mark stale Queued/Running jobs left by a prior terminated process as Failed."""
        active_set = set(active_job_ids or [])
        with self._write_lock, self._connect() as conn:
            stale = conn.execute(
                "SELECT job_id FROM bulk_jobs WHERE status IN ('Queued', 'Running')"
            ).fetchall()
            targets = [r["job_id"] for r in stale if r["job_id"] not in active_set]
            if not targets:
                return 0
            conn.execute("BEGIN IMMEDIATE")
            try:
                for jid in targets:
                    conn.execute(
                        """
                        UPDATE bulk_job_rows
                        SET status = 'FAILED',
                            error_message = 'Interrupted by application restart; safe to retry.',
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ? AND status = 'PENDING'
                        """,
                        (jid,),
                    )
                    conn.execute(
                        """
                        UPDATE bulk_jobs
                        SET status = 'Failed',
                            error_message = 'Interrupted by application restart; failed rows can be retried.',
                            completed_at = CURRENT_TIMESTAMP,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ?
                        """,
                        (jid,),
                    )
                    self._recompute_bulk_job_metrics(conn, jid)
                conn.commit()
                return len(targets)
            except Exception:
                conn.rollback()
                raise

    def log_webhook_delivery(
        self,
        ticket_id: Optional[int],
        event_type: str,
        target_url: str,
        attempt_count: int,
        status: str,
        http_status: Optional[int],
        error_message: str,
        payload: Dict[str, Any],
    ) -> int:
        """Persist webhook delivery outcome and retry metadata to SQLite."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO webhook_deliveries (
                    ticket_id, event_type, target_url, attempt_count,
                    status, http_status, error_message, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    event_type,
                    target_url,
                    int(attempt_count),
                    status,
                    http_status,
                    error_message,
                    json.dumps(payload),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_webhook_deliveries(
        self, ticket_id: Optional[int] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List recorded webhook delivery attempts ordered newest-first."""
        clauses: List[str] = []
        params: List[Any] = []
        if ticket_id is not None:
            clauses.append("ticket_id = ?")
            params.append(int(ticket_id))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM webhook_deliveries {where_sql} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def ping(self) -> bool:
        """Verify SQLite database readability cleanly for health checks."""
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
            return True

    def log_inference_event(
        self,
        ticket_id: Optional[int],
        model_id: str,
        task: str,
        model_loading_time_ms: float,
        inference_time_ms: float,
        status: str = "SUCCESS",
        error_message: str = "",
        model_revision: str = "",
        config_hash: str = "",
        config_snapshot: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Record an actual model inference attempt with revision and config traceability."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inference_events (
                    ticket_id, model_id, model_revision, task, status, error_message,
                    config_hash, config_snapshot_json,
                    model_loading_time_ms, inference_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    model_id,
                    model_revision,
                    task,
                    status,
                    error_message,
                    config_hash,
                    json.dumps(config_snapshot or {}),
                    float(model_loading_time_ms),
                    float(inference_time_ms),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def log_routing_event(
        self,
        ticket_id: Optional[int],
        task: str,
        language_code: str,
        routing_strategy: str,
        preferred_model_id: str,
        selected_model_id: str,
        selected_model_key: str = "",
        alternative_models: Optional[List[Dict[str, Any]]] = None,
        selection_reason: str = "",
        hardware_device: str = "cpu",
        available_ram_mb: Optional[float] = None,
        fallback_triggered: bool = False,
        fallback_events: Optional[List[Dict[str, Any]]] = None,
        inference_time_ms: float = 0.0,
        load_time_ms: float = 0.0,
        status: str = "SUCCESS",
    ) -> int:
        """Persist a dynamic model routing decision, alternatives, latency, and fallback events."""
        with self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO routing_events (
                    ticket_id, task, language_code, routing_strategy,
                    preferred_model_id, selected_model_id, selected_model_key,
                    alternative_models_json, selection_reason, hardware_device,
                    available_ram_mb, fallback_triggered, fallback_events_json,
                    inference_time_ms, load_time_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    task,
                    language_code,
                    routing_strategy,
                    preferred_model_id,
                    selected_model_id,
                    selected_model_key,
                    json.dumps(alternative_models or []),
                    selection_reason,
                    hardware_device,
                    float(available_ram_mb) if available_ram_mb is not None else None,
                    1 if fallback_triggered else 0,
                    json.dumps(fallback_events or []),
                    float(inference_time_ms),
                    float(load_time_ms),
                    status,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_routing_events(
        self, limit: int = 200, ticket_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """List dynamic model routing decisions and fallback logs newest-first."""
        with self._connect() as conn:
            if ticket_id is not None:
                rows = conn.execute(
                    "SELECT * FROM routing_events WHERE ticket_id = ? ORDER BY id DESC LIMIT ?",
                    (int(ticket_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM routing_events ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            result: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["alternative_models"] = json.loads(
                    item.get("alternative_models_json") or "[]"
                )
                item["fallback_events"] = json.loads(
                    item.get("fallback_events_json") or "[]"
                )
                result.append(item)
            return result

    def get_model_runtime_stats(self) -> Dict[str, Dict[str, Any]]:
        """Aggregate measured latency and recent failure history per model_id from inference_events."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT model_id, status, inference_time_ms, model_loading_time_ms, error_message
                FROM inference_events
                ORDER BY id DESC
                """
            ).fetchall()

        stats: Dict[str, Dict[str, Any]] = {}
        seen_success: set[str] = set()
        for r in rows:
            mid = r["model_id"]
            if mid not in stats:
                stats[mid] = {
                    "total_calls": 0,
                    "success_calls": 0,
                    "failed_calls": 0,
                    "consecutive_failures": 0,
                    "avg_latency_ms": None,
                    "last_error": "",
                    "_lat_sum": 0.0,
                }
            entry = stats[mid]
            entry["total_calls"] += 1
            if r["status"] == "SUCCESS":
                entry["success_calls"] += 1
                entry["_lat_sum"] += float(r["inference_time_ms"] or 0.0)
                seen_success.add(mid)
            else:
                entry["failed_calls"] += 1
                if not entry["last_error"]:
                    entry["last_error"] = r["error_message"] or ""
                if mid not in seen_success:
                    entry["consecutive_failures"] += 1

        for entry in stats.values():
            succ = entry["success_calls"]
            lat_sum = entry.pop("_lat_sum")
            if succ > 0:
                entry["avg_latency_ms"] = round(lat_sum / succ, 2)
        return stats

    def get_measured_benchmark_scores(self) -> Dict[str, Dict[str, Any]]:
        """Load actual measured accuracy & Macro F1 metrics persisted by Model Lab regression runs."""
        scores: Dict[str, Dict[str, Any]] = {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT dataset_name, report_json FROM regression_reports ORDER BY id DESC"
            ).fetchall()
        for r in rows:
            try:
                rep = json.loads(r["report_json"] or "{}")
            except Exception:
                continue
            for side_key in ("candidate", "baseline"):
                side = rep.get(side_key)
                if not isinstance(side, dict):
                    continue
                mid = side.get("model_id")
                if not mid or mid in scores:
                    continue
                acc = side.get("accuracy")
                f1 = side.get("macro_f1")
                if acc is not None or f1 is not None:
                    scores[mid] = {
                        "accuracy": float(acc) if acc is not None else None,
                        "macro_f1": float(f1) if f1 is not None else None,
                        "source": f"Measured Regression Report ({r['dataset_name']})",
                    }
        return scores

    def get_ticket(self, ticket_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single ticket by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def _build_ticket_filter_clause(
        search_query: Optional[str] = None,
        category: Optional[str] = None,
        department: Optional[str] = None,
        priority: Optional[str] = None,
        ticket_status: Optional[str] = None,
        human_review_status: Optional[str] = None,
        review_outcome: Optional[str] = None,
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if search_query and search_query.strip():
            clauses.append("(original_message LIKE ? OR CAST(id AS TEXT) = ?)")
            term = f"%{search_query.strip()}%"
            params.extend([term, search_query.strip()])
        if category:
            clauses.append("(final_category = ? OR predicted_category = ?)")
            params.extend([category, category])
        if department:
            clauses.append("assigned_department = ?")
            params.append(department)
        if priority:
            clauses.append("suggested_priority = ?")
            params.append(priority)
        if ticket_status:
            clauses.append("ticket_status = ?")
            params.append(ticket_status)
        if human_review_status:
            clauses.append("human_review_status = ?")
            params.append(human_review_status)
        if review_outcome:
            clauses.append("review_outcome = ?")
            params.append(review_outcome)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def list_tickets(
        self,
        search_query: Optional[str] = None,
        category: Optional[str] = None,
        department: Optional[str] = None,
        priority: Optional[str] = None,
        ticket_status: Optional[str] = None,
        human_review_status: Optional[str] = None,
        review_outcome: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List tickets ordered newest-first with optional search and field filters."""
        where_sql, params = self._build_ticket_filter_clause(
            search_query=search_query,
            category=category,
            department=department,
            priority=priority,
            ticket_status=ticket_status,
            human_review_status=human_review_status,
            review_outcome=review_outcome,
        )
        query = f"SELECT * FROM tickets {where_sql} ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def list_tickets_paginated(
        self,
        search_query: Optional[str] = None,
        category: Optional[str] = None,
        department: Optional[str] = None,
        priority: Optional[str] = None,
        ticket_status: Optional[str] = None,
        human_review_status: Optional[str] = None,
        review_outcome: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Return DB-level LIMIT/OFFSET ticket page and matching total row count."""
        where_sql, params = self._build_ticket_filter_clause(
            search_query=search_query,
            category=category,
            department=department,
            priority=priority,
            ticket_status=ticket_status,
            human_review_status=human_review_status,
            review_outcome=review_outcome,
        )
        safe_limit = max(1, int(limit))
        safe_offset = max(0, int(offset))
        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM tickets {where_sql}", params
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"SELECT * FROM tickets {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
                params + [safe_limit, safe_offset],
            ).fetchall()
            return [dict(r) for r in rows], total

    def update_ticket_fields(self, ticket_id: int, updates: Dict[str, Any]) -> bool:
        """Update allowed human-editable fields while preserving original AI predictions."""
        allowed = {
            "ticket_status",
            "final_category",
            "assigned_department",
            "suggested_priority",
            "human_review_status",
            "review_outcome",
            "reviewer_notes",
            "responded_at",
            "escalation_status",
            "sla_target_hours",
            "sla_deadline_at",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return False

        extra_sql = ""
        extra_params: List[Any] = []
        if updates.get("mark_reviewed"):
            extra_sql += ", reviewed_at = CURRENT_TIMESTAMP"

        now_str = format_utc_timestamp(datetime.now(timezone.utc))
        if (
            filtered.get("ticket_status") in ("In Progress", "Resolved")
            and "responded_at" not in filtered
        ):
            extra_sql += ", responded_at = COALESCE(responded_at, ?)"
            extra_params.append(now_str)

        with self._connect() as conn:
            if "suggested_priority" in filtered:
                row = conn.execute(
                    "SELECT created_at, escalation_status FROM tickets WHERE id = ?",
                    (ticket_id,),
                ).fetchone()
                if row:
                    targets = self.get_sla_targets()
                    deadline_str, tgt_hours = compute_sla_deadline(
                        row["created_at"], filtered["suggested_priority"], sla_targets=targets
                    )
                    filtered["sla_target_hours"] = tgt_hours
                    filtered["sla_deadline_at"] = deadline_str
                    if (
                        filtered["suggested_priority"] == "Critical"
                        and (row["escalation_status"] or "None") == "None"
                        and "escalation_status" not in filtered
                    ):
                        filtered["escalation_status"] = "Recommended"

            set_clause = ", ".join(f"{col} = ?" for col in filtered)
            params = list(filtered.values()) + extra_params + [ticket_id]
            cur = conn.execute(
                f"UPDATE tickets SET {set_clause}{extra_sql}, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                params,
            )
            conn.commit()
            return cur.rowcount > 0

    def record_feedback(self, feedback: Dict[str, Any]) -> int:
        """Store a human review feedback entry as immutable evaluation data."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ticket_feedback (
                    ticket_id, original_category, final_category, category_model_score,
                    original_sentiment, original_department, final_department,
                    original_priority, final_priority, reviewer_notes, review_outcome
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(feedback["ticket_id"]),
                    feedback["original_category"],
                    feedback["final_category"],
                    float(feedback["category_model_score"]),
                    feedback["original_sentiment"],
                    feedback["original_department"],
                    feedback["final_department"],
                    feedback["original_priority"],
                    feedback["final_priority"],
                    feedback.get("reviewer_notes", ""),
                    feedback["review_outcome"],
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_feedback(self) -> List[Dict[str, Any]]:
        """Return all stored human review feedback records ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM ticket_feedback ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def set_ticket_explainability(
        self, ticket_id: int, explainability: Dict[str, Any]
    ) -> bool:
        """Persist generated model explainability payload without altering original AI fields."""
        with self._write_lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE tickets SET explainability_json = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (json.dumps(explainability, sort_keys=True), int(ticket_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def append_ticket_audit_event(
        self,
        ticket_id: int,
        event_type: str,
        actor: str,
        summary: str,
        previous_state: Optional[Dict[str, Any]] = None,
        new_state: Optional[Dict[str, Any]] = None,
        details: Optional[Dict[str, Any]] = None,
        created_at: Optional[str] = None,
    ) -> int:
        """Append an immutable chronological audit event for a ticket."""
        ts = created_at or format_utc_timestamp(datetime.now(timezone.utc))
        with self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ticket_audit_events (
                    ticket_id, event_type, actor, summary,
                    previous_state_json, new_state_json, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(ticket_id),
                    event_type,
                    actor.strip() or "system",
                    summary,
                    json.dumps(previous_state or {}, sort_keys=True),
                    json.dumps(new_state or {}, sort_keys=True),
                    json.dumps(details or {}, sort_keys=True),
                    ts,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_ticket_audit_events(self, ticket_id: int) -> List[Dict[str, Any]]:
        """List append-only audit events for a ticket in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ticket_audit_events WHERE ticket_id = ? ORDER BY id ASC",
                (int(ticket_id),),
            ).fetchall()
            result: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["previous_state"] = json.loads(
                    item.get("previous_state_json") or "{}"
                )
                item["new_state"] = json.loads(item.get("new_state_json") or "{}")
                item["details"] = json.loads(item.get("details_json") or "{}")
                result.append(item)
            return result

    def upsert_ticket_embedding(
        self,
        ticket_id: int,
        model_id: str,
        model_version: str,
        embedding: List[float],
    ) -> None:
        """Store or regenerate a ticket's sentence embedding with model metadata."""
        payload = json.dumps([float(v) for v in embedding])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ticket_embeddings (
                    ticket_id, model_id, model_version, dimensions, embedding_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    model_id = excluded.model_id,
                    model_version = excluded.model_version,
                    dimensions = excluded.dimensions,
                    embedding_json = excluded.embedding_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (int(ticket_id), model_id, model_version, len(embedding), payload),
            )
            conn.commit()

    def get_ticket_embedding(self, ticket_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve stored embedding metadata and vector for a single ticket."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM ticket_embeddings WHERE ticket_id = ?", (int(ticket_id),)
            ).fetchone()
            return dict(row) if row else None

    def list_ticket_embeddings(
        self,
        model_id: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Join stored embeddings with ticket fields, optionally scoped to model & version."""
        clauses: List[str] = []
        params: List[Any] = []
        if model_id:
            clauses.append("e.model_id = ?")
            params.append(model_id)
        if model_version:
            clauses.append("e.model_version = ?")
            params.append(model_version)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT e.ticket_id, e.model_id, e.model_version, e.dimensions, e.embedding_json,
                   t.original_message, t.predicted_category, t.final_category,
                   t.assigned_department, t.ticket_status
            FROM ticket_embeddings e
            JOIN tickets t ON t.id = e.ticket_id
            {where_sql}
            ORDER BY e.ticket_id DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def list_tickets_needing_embedding(
        self, model_id: str, model_version: str
    ) -> List[Dict[str, Any]]:
        """Return tickets missing an embedding or generated with an older model/version."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.original_message
                FROM tickets t
                LEFT JOIN ticket_embeddings e ON e.ticket_id = t.id
                WHERE e.ticket_id IS NULL
                   OR e.model_id != ?
                   OR e.model_version != ?
                ORDER BY t.id ASC
                """,
                (model_id, model_version),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_embedding_status_rows(self) -> List[Dict[str, Any]]:
        """Return lightweight per-ticket language & stored embedding version in one SQL query."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.id, COALESCE(t.detected_language, 'en') AS detected_language,
                       e.model_id, e.model_version
                FROM tickets t
                LEFT JOIN ticket_embeddings e ON e.ticket_id = t.id
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_duplicate_relation(
        self,
        ticket_id: int,
        duplicate_status: str,
        related_ticket_id: Optional[int],
    ) -> bool:
        """Record human confirmation/dismissal of duplicate relation without deleting tickets."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE tickets
                SET duplicate_status = ?, duplicate_of_ticket_id = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (duplicate_status, related_ticket_id, int(ticket_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_inference_events(
        self, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Return stored inference events ordered newest-first, optionally bounded by limit."""
        with self._connect() as conn:
            if limit is not None:
                rows = conn.execute(
                    "SELECT * FROM inference_events ORDER BY id DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM inference_events ORDER BY id DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_inference_event_stats(self) -> Dict[str, Any]:
        """Compute exact aggregate telemetry across all inference events via SQLite."""
        with self._connect() as conn:
            summary_row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END) AS total_success,
                    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) AS total_failed,
                    AVG(CASE WHEN status = 'SUCCESS' THEN inference_time_ms END) AS avg_inference_ms,
                    AVG(CASE WHEN status = 'SUCCESS' AND model_loading_time_ms > 0 THEN model_loading_time_ms END) AS avg_cold_load_ms
                FROM inference_events
                """
            ).fetchone()
            model_rows = conn.execute(
                """
                SELECT
                    model_id,
                    COUNT(*) AS requests,
                    AVG(inference_time_ms) AS avg_latency_ms,
                    MAX(inference_time_ms) AS max_latency_ms,
                    AVG(model_loading_time_ms) AS avg_load_ms
                FROM inference_events
                WHERE status = 'SUCCESS'
                GROUP BY model_id
                ORDER BY requests DESC, avg_latency_ms ASC
                """
            ).fetchall()
            return {
                "total_success": int(summary_row["total_success"] or 0) if summary_row else 0,
                "total_failed": int(summary_row["total_failed"] or 0) if summary_row else 0,
                "avg_inference_ms": (
                    float(summary_row["avg_inference_ms"])
                    if summary_row and summary_row["avg_inference_ms"] is not None
                    else None
                ),
                "avg_cold_load_ms": (
                    float(summary_row["avg_cold_load_ms"])
                    if summary_row and summary_row["avg_cold_load_ms"] is not None
                    else None
                ),
                "per_model": [dict(r) for r in model_rows],
            }

    def insert_kb_document(
        self,
        title: str,
        source_filename: str,
        file_type: str,
        category: str,
        raw_content: str,
        content_hash: str,
    ) -> int:
        """Store a knowledge-base document and return its ID."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO kb_documents (
                    title, source_filename, file_type, category, raw_content, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (title, source_filename, file_type, category, raw_content, content_hash),
            )
            conn.commit()
            return int(cur.lastrowid)

    def replace_kb_chunks(self, doc_id: int, chunks: List[Dict[str, Any]]) -> None:
        """Replace all chunks and embeddings for a KB document."""
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks WHERE doc_id = ?", (int(doc_id),))
            for item in chunks:
                conn.execute(
                    """
                    INSERT INTO kb_chunks (
                        doc_id, chunk_index, title, category, source_filename,
                        excerpt, model_id, model_version, embedding_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(doc_id),
                        int(item["chunk_index"]),
                        item["title"],
                        item["category"],
                        item["source_filename"],
                        item["excerpt"],
                        item["model_id"],
                        item["model_version"],
                        json.dumps([float(v) for v in item["embedding"]]),
                    ),
                )
            conn.execute(
                "UPDATE kb_documents SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (int(doc_id),),
            )
            conn.commit()

    def list_kb_documents(self) -> List[Dict[str, Any]]:
        """List all indexed KB documents with chunk counts and embedding metadata."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.title, d.source_filename, d.file_type, d.category,
                       d.content_hash, d.created_at, d.updated_at,
                       COUNT(c.id) AS chunk_count,
                       MAX(c.model_id) AS model_id,
                       MAX(c.model_version) AS model_version
                FROM kb_documents d
                LEFT JOIN kb_chunks c ON c.doc_id = d.id
                GROUP BY d.id
                ORDER BY d.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_kb_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single KB document including its raw content."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM kb_documents WHERE id = ?", (int(doc_id),)
            ).fetchone()
            return dict(row) if row else None

    def delete_kb_document(self, doc_id: int) -> bool:
        """Delete a KB document and its associated chunks."""
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks WHERE doc_id = ?", (int(doc_id),))
            cur = conn.execute("DELETE FROM kb_documents WHERE id = ?", (int(doc_id),))
            conn.commit()
            return cur.rowcount > 0

    def list_kb_chunks(
        self,
        doc_id: Optional[int] = None,
        model_id: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return stored KB chunks and embeddings with optional filters."""
        clauses: List[str] = []
        params: List[Any] = []
        if doc_id is not None:
            clauses.append("doc_id = ?")
            params.append(int(doc_id))
        if model_id:
            clauses.append("model_id = ?")
            params.append(model_id)
        if model_version:
            clauses.append("model_version = ?")
            params.append(model_version)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM kb_chunks {where_sql} ORDER BY doc_id DESC, chunk_index ASC",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Model Versioning & Regression Audit Persistence ---

    def create_model_version(
        self,
        model_key: str,
        version_label: str,
        model_id: str,
        requested_revision: str,
        resolved_revision: str,
        task: str,
        config_snapshot: Dict[str, Any],
        config_hash: str,
        status: str = "CANDIDATE",
        regression_report_id: Optional[int] = None,
    ) -> int:
        """Persist a new model version entry without displacing the active model."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_versions (
                    model_key, version_label, model_id, requested_revision,
                    resolved_revision, task, config_json, config_hash,
                    status, regression_report_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_key,
                    version_label,
                    model_id,
                    requested_revision,
                    resolved_revision,
                    task,
                    json.dumps(config_snapshot, sort_keys=True),
                    config_hash,
                    status,
                    regression_report_id,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_active_resolved_revision(
        self, model_key: str, resolved_revision: str
    ) -> None:
        """Record the immutable SHA resolved on model load for the active version row."""
        if not resolved_revision:
            return
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE model_versions
                SET resolved_revision = ?
                WHERE model_key = ? AND status = 'ACTIVE'
                """,
                (resolved_revision, model_key),
            )
            conn.commit()

    def list_model_versions(
        self, model_key: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List active and historical model versions ordered newest-first."""
        clauses: List[str] = []
        params: List[Any] = []
        if model_key:
            clauses.append("model_key = ?")
            params.append(model_key)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_versions {where_sql} ORDER BY id DESC", params
            ).fetchall()
            return [dict(r) for r in rows]

    def get_model_version(self, version_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single model version record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_versions WHERE id = ?", (int(version_id),)
            ).fetchone()
            return dict(row) if row else None

    def get_active_model_version(self, model_key: str) -> Optional[Dict[str, Any]]:
        """Return the currently active model version record for a registry slot."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_versions WHERE model_key = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
                (model_key,),
            ).fetchone()
            return dict(row) if row else None

    def promote_model_version(
        self,
        version_id: int,
        approved_by: str,
        approval_note: str = "",
        regression_report_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Atomically archive previous ACTIVE version and promote an approved candidate."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_versions WHERE id = ?", (int(version_id),)
            ).fetchone()
            if not row:
                raise ValueError(f"Model version #{version_id} not found.")
            target_key = row["model_key"]

            conn.execute("BEGIN")
            try:
                conn.execute(
                    """
                    UPDATE model_versions
                    SET status = 'ARCHIVED', retired_at = CURRENT_TIMESTAMP
                    WHERE model_key = ? AND status = 'ACTIVE' AND id != ?
                    """,
                    (target_key, int(version_id)),
                )
                conn.execute(
                    """
                    UPDATE model_versions
                    SET status = 'ACTIVE',
                        approved_by = ?,
                        approval_note = ?,
                        regression_report_id = COALESCE(?, regression_report_id),
                        activated_at = CURRENT_TIMESTAMP,
                        retired_at = NULL
                    WHERE id = ?
                    """,
                    (approved_by, approval_note, regression_report_id, int(version_id)),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        updated = self.get_model_version(version_id)
        assert updated is not None
        return updated

    def reject_model_version(
        self, version_id: int, rejected_by: str, reason: str = ""
    ) -> bool:
        """Mark a candidate model version REJECTED while preserving it in history."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE model_versions
                SET status = 'REJECTED', approved_by = ?, approval_note = ?, retired_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status = 'CANDIDATE'
                """,
                (rejected_by, reason, int(version_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def save_regression_report(self, report: Dict[str, Any]) -> int:
        """Persist an automated model configuration comparison & regression report."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO regression_reports (
                    task, dataset_name, sample_count,
                    baseline_label, baseline_model_id, baseline_revision, baseline_config_hash,
                    candidate_label, candidate_model_id, candidate_revision, candidate_config_hash,
                    accuracy_delta, macro_f1_delta, latency_delta_ms,
                    has_regression, warnings_json, verdict, report_markdown, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report["task"],
                    report["dataset_name"],
                    int(report["sample_count"]),
                    report["baseline_label"],
                    report["baseline_model_id"],
                    report["baseline_revision"],
                    report["baseline_config_hash"],
                    report["candidate_label"],
                    report["candidate_model_id"],
                    report["candidate_revision"],
                    report["candidate_config_hash"],
                    float(report["accuracy_delta"]),
                    float(report["macro_f1_delta"]),
                    float(report["latency_delta_ms"]),
                    1 if report["has_regression"] else 0,
                    json.dumps(report.get("warnings", [])),
                    report["verdict"],
                    report["report_markdown"],
                    json.dumps(report.get("report_json", {}), sort_keys=True),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_regression_report(self, report_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single persisted regression report by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM regression_reports WHERE id = ?", (int(report_id),)
            ).fetchone()
            return dict(row) if row else None

    def list_regression_reports(self, limit: int = 30) -> List[Dict[str, Any]]:
        """List persisted regression evaluation reports newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM regression_reports ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]
