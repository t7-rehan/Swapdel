"""SQLite persistence layer for Swapdel tickets and inference logs."""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection, ensuring the parent directory exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the tickets table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                message TEXT NOT NULL,
                category TEXT NOT NULL,
                category_confidence REAL NOT NULL,
                all_scores_json TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                sentiment_confidence REAL NOT NULL,
                department TEXT NOT NULL,
                priority TEXT NOT NULL,
                needs_human_review INTEGER NOT NULL,
                review_reason TEXT NOT NULL,
                classifier_latency_ms REAL NOT NULL,
                sentiment_latency_ms REAL NOT NULL,
                total_latency_ms REAL NOT NULL
            )
            """
        )
        conn.commit()


def save_ticket(record: Dict[str, Any], db_path: Path = DB_PATH) -> int:
    """Persist a routed ticket and return its generated ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (
                message, category, category_confidence, all_scores_json,
                sentiment, sentiment_confidence, department, priority,
                needs_human_review, review_reason,
                classifier_latency_ms, sentiment_latency_ms, total_latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["message"],
                record["category"],
                float(record["category_confidence"]),
                json.dumps(record["all_scores"]),
                record["sentiment"],
                float(record["sentiment_confidence"]),
                record["department"],
                record["priority"],
                1 if record["needs_human_review"] else 0,
                record["review_reason"],
                float(record["classifier_latency_ms"]),
                float(record["sentiment_latency_ms"]),
                float(record["total_latency_ms"]),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_tickets(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return all tickets ordered by newest first as a DataFrame."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM tickets ORDER BY id DESC", conn)
