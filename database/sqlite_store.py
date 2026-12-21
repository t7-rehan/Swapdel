"""SQLite persistence layer for Swapdel tickets, inference events, and HITL feedback."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config.settings import DB_PATH, ESCALATION_STATUSES, PRIORITY_LEVELS, SLA_TARGET_HOURS
from core.sla import compute_sla_deadline, format_utc_timestamp


class SQLiteStore:
    """Manages SQLite schema, ticket persistence, inference logs, and human feedback."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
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
                    model_ids TEXT NOT NULL,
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
                    task TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'SUCCESS',
                    error_message TEXT NOT NULL DEFAULT '',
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
            self._ensure_column(
                conn, "inference_events", "status", "TEXT NOT NULL DEFAULT 'SUCCESS'"
            )
            self._ensure_column(
                conn, "inference_events", "error_message", "TEXT NOT NULL DEFAULT ''"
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

    def insert_ticket(self, record: Dict[str, Any]) -> int:
        """Insert a new ticket preserving immutable original AI predictions and SLA targets."""
        sla_targets = self.get_sla_targets()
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

        with self._connect() as conn:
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
                    model_ids, model_loading_time_ms, inference_time_ms,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    json.dumps(record["model_ids"]),
                    float(record["model_loading_time_ms"]),
                    float(record["inference_time_ms"]),
                    created_at_str,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def log_inference_event(
        self,
        ticket_id: Optional[int],
        model_id: str,
        task: str,
        model_loading_time_ms: float,
        inference_time_ms: float,
        status: str = "SUCCESS",
        error_message: str = "",
    ) -> int:
        """Record an actual model inference attempt (SUCCESS or FAILED)."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inference_events (
                    ticket_id, model_id, task, status, error_message,
                    model_loading_time_ms, inference_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    model_id,
                    task,
                    status,
                    error_message,
                    float(model_loading_time_ms),
                    float(inference_time_ms),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_ticket(self, ticket_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single ticket by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
            return dict(row) if row else None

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
        query = f"SELECT * FROM tickets {where_sql} ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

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

    def list_inference_events(self) -> List[Dict[str, Any]]:
        """Return all logged inference events ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM inference_events ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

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
