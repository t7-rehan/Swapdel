"""SQLite persistence layer for Swapdel tickets and inference event logs."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config.settings import DB_PATH


class SQLiteStore:
    """Manages SQLite schema, ticket persistence, and inference event logs."""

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
        """Create and migrate tickets and inference_events tables."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_message TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    category_model_score REAL NOT NULL,
                    alternative_scores_json TEXT NOT NULL DEFAULT '[]',
                    sentiment TEXT NOT NULL,
                    sentiment_model_score REAL NOT NULL,
                    sentiment_scores_json TEXT NOT NULL DEFAULT '{}',
                    assigned_department TEXT NOT NULL,
                    suggested_priority TEXT NOT NULL,
                    priority_reason TEXT NOT NULL,
                    human_review_status TEXT NOT NULL,
                    review_reason TEXT NOT NULL DEFAULT '',
                    ticket_status TEXT NOT NULL DEFAULT 'New',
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
            self._ensure_column(
                conn, "tickets", "alternative_scores_json", "TEXT NOT NULL DEFAULT '[]'"
            )
            self._ensure_column(
                conn, "tickets", "sentiment_scores_json", "TEXT NOT NULL DEFAULT '{}'"
            )
            self._ensure_column(conn, "tickets", "review_reason", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(
                conn, "inference_events", "status", "TEXT NOT NULL DEFAULT 'SUCCESS'"
            )
            self._ensure_column(
                conn, "inference_events", "error_message", "TEXT NOT NULL DEFAULT ''"
            )
            conn.commit()

    def insert_ticket(self, record: Dict[str, Any]) -> int:
        """Insert a new ticket and return its generated ID."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tickets (
                    original_message, predicted_category, category_model_score,
                    alternative_scores_json, sentiment, sentiment_model_score,
                    sentiment_scores_json, assigned_department, suggested_priority,
                    priority_reason, human_review_status, review_reason,
                    ticket_status, model_ids, model_loading_time_ms, inference_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["original_message"],
                    record["predicted_category"],
                    float(record["category_model_score"]),
                    json.dumps(record.get("alternative_scores", [])),
                    record["sentiment"],
                    float(record["sentiment_model_score"]),
                    json.dumps(record.get("sentiment_scores", {})),
                    record["assigned_department"],
                    record["suggested_priority"],
                    record["priority_reason"],
                    record["human_review_status"],
                    record.get("review_reason", ""),
                    record.get("ticket_status", "New"),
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
    ) -> List[Dict[str, Any]]:
        """List tickets ordered newest-first with optional search and field filters."""
        clauses: List[str] = []
        params: List[Any] = []
        if search_query and search_query.strip():
            clauses.append("(original_message LIKE ? OR CAST(id AS TEXT) = ?)")
            term = f"%{search_query.strip()}%"
            params.extend([term, search_query.strip()])
        if category:
            clauses.append("predicted_category = ?")
            params.append(category)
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

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM tickets {where_sql} ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def update_ticket_fields(self, ticket_id: int, updates: Dict[str, Any]) -> bool:
        """Update allowed fields on a ticket and refresh updated_at."""
        allowed = {
            "ticket_status",
            "assigned_department",
            "suggested_priority",
            "human_review_status",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return False

        set_clause = ", ".join(f"{col} = ?" for col in filtered)
        params = list(filtered.values()) + [ticket_id]
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE tickets SET {set_clause}, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                params,
            )
            conn.commit()
            return cur.rowcount > 0

    def list_inference_events(self) -> List[Dict[str, Any]]:
        """Return all logged inference events ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM inference_events ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]
