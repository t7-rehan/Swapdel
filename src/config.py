"""Centralized configuration for Swapdel."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "swapdel.db"

CLASSIFIER_MODEL_ID = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
SENTIMENT_MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

CATEGORIES = [
    "Billing/Payment",
    "Delivery/Shipping",
    "Technical Issue",
    "Refund/Return",
    "Account/Login",
    "General Inquiry",
]

DEPARTMENT_MAP = {
    "Billing/Payment": "Finance",
    "Delivery/Shipping": "Logistics",
    "Technical Issue": "Technical Support",
    "Refund/Return": "Returns Team",
    "Account/Login": "Account Support",
    "General Inquiry": "General Support",
}

MIN_MESSAGE_LENGTH = 5
MAX_MESSAGE_LENGTH = 2000

REVIEW_CONFIDENCE_THRESHOLD = 0.45
REVIEW_MARGIN_THRESHOLD = 0.10

URGENT_KEYWORDS = (
    "outage",
    "down",
    "locked out",
    "unauthorized",
    "fraud",
    "charged twice",
    "urgent",
    "immediately",
    "cannot login",
    "can't login",
)
