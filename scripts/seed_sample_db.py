"""Generate a sanitized synthetic SQLite sample database for local Swapdel testing."""

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.sqlite_store import SQLiteStore

SAMPLE_RECORDS = [
    {
        "original_message": "Sample: My card was charged twice for synthetic order #1001.",
        "predicted_category": "Billing/Payment",
        "category_model_score": 0.91,
        "alternative_scores": [{"category": "Refund/Return", "model_score": 0.06}],
        "sentiment": "NEGATIVE",
        "sentiment_model_score": 0.84,
        "sentiment_scores": {"POSITIVE": 0.02, "NEUTRAL": 0.14, "NEGATIVE": 0.84},
        "assigned_department": "Finance",
        "suggested_priority": "High",
        "priority_reason": "High urgency signal (Payment failures) extracted from message: 'charged twice'",
        "urgency_signals": ["Payment failures"],
        "urgency_evidence": ["charged twice"],
        "priority_basis": "Deterministic Urgency Rule (Sentiment Independent)",
        "priority_confidence_note": "Rule-based match on Payment failures",
        "human_review_status": "AUTO_APPROVED",
        "review_reason": "Classification score and margin above review thresholds",
        "external_ticket_ref": "DEMO-1001",
        "model_ids": {
            "classification": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
            "sentiment": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        },
        "model_loading_time_ms": 0.0,
        "inference_time_ms": 120.0,
    },
    {
        "original_message": "Sample: Could you confirm your weekend support schedule?",
        "predicted_category": "General Inquiry",
        "category_model_score": 0.88,
        "alternative_scores": [{"category": "Account/Login", "model_score": 0.07}],
        "sentiment": "NEUTRAL",
        "sentiment_model_score": 0.90,
        "sentiment_scores": {"POSITIVE": 0.06, "NEUTRAL": 0.90, "NEGATIVE": 0.04},
        "assigned_department": "General Support",
        "suggested_priority": "Low",
        "priority_reason": "No urgency or operational impact indicators detected; sentiment ignored",
        "human_review_status": "AUTO_APPROVED",
        "review_reason": "Classification score and margin above review thresholds",
        "external_ticket_ref": "DEMO-1002",
        "model_ids": {
            "classification": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
            "sentiment": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        },
        "model_loading_time_ms": 0.0,
        "inference_time_ms": 95.0,
    },
]


def seed_sanitized_db(db_path: Path, overwrite: bool = False) -> int:
    """Create a synthetic demo database without overwriting existing private ticket data by default."""
    if db_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing database '{db_path}'. Pass --overwrite explicitly."
            )
        db_path.unlink()

    store = SQLiteStore(db_path=db_path)
    inserted = 0
    for rec in SAMPLE_RECORDS:
        store.insert_ticket(rec)
        inserted += 1
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a sanitized Swapdel demo SQLite DB.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=ROOT_DIR / "data" / "swapdel_sample.db",
        help="Target path for synthetic sample DB (defaults to data/swapdel_sample.db).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the target sample DB if it already exists.",
    )
    args = parser.parse_args()
    count = seed_sanitized_db(args.db_path, overwrite=args.overwrite)
    print(f"Seeded {count} sanitized sample tickets into {args.db_path}")


if __name__ == "__main__":
    main()
