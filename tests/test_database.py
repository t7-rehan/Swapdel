"""Unit tests for SQLite persistence."""

from src.db.database import fetch_tickets, save_ticket


def test_save_and_fetch_ticket(tmp_path):
    db_file = tmp_path / "test_swapdel.db"
    ticket_id = save_ticket(
        {
            "message": "My package has not arrived yet.",
            "category": "Delivery/Shipping",
            "category_confidence": 0.91,
            "all_scores": [("Delivery/Shipping", 0.91), ("General Inquiry", 0.09)],
            "sentiment": "NEGATIVE",
            "sentiment_confidence": 0.88,
            "department": "Logistics",
            "priority": "Medium",
            "needs_human_review": False,
            "review_reason": "",
            "classifier_latency_ms": 42.5,
            "sentiment_latency_ms": 18.2,
            "total_latency_ms": 61.0,
        },
        db_path=db_file,
    )
    assert ticket_id == 1

    df = fetch_tickets(db_path=db_file)
    assert len(df) == 1
    assert df.iloc[0]["department"] == "Logistics"
    assert df.iloc[0]["needs_human_review"] == 0
