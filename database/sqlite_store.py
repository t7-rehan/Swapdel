"""SQLite persistence layer for Swapdel tickets, inference events, and HITL feedback."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config.settings import DB_PATH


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

    def insert_ticket(self, record: Dict[str, Any]) -> int:
        """Insert a new ticket preserving immutable original AI predictions."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tickets (
                    original_message, predicted_category, final_category,
                    category_model_score, alternative_scores_json,
                    sentiment, sentiment_model_score, sentiment_scores_json,
                    original_department, assigned_department,
                    original_priority, suggested_priority, priority_reason,
                    human_review_status, review_reason, review_outcome,
                    ticket_status, detected_language, language_name,
                    translated_message, translation_model_id,
                    model_ids, model_loading_time_ms, inference_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    record.get("original_priority", record["suggested_priority"]),
                    record["suggested_priority"],
                    record["priority_reason"],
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
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return False

        extra_sql = ""
        if updates.get("mark_reviewed"):
            extra_sql = ", reviewed_at = CURRENT_TIMESTAMP"

        set_clause = ", ".join(f"{col} = ?" for col in filtered)
        params = list(filtered.values()) + [ticket_id]
        with self._connect() as conn:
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
