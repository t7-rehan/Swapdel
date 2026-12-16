"""Centralized configuration for Swapdel backend, AI orchestration, and UI metadata."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "swapdel.db"

# Pretrained Hugging Face model IDs
CLASSIFIER_MODEL_ID = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
SENTIMENT_MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

MODEL_METADATA = {
    "classification": {
        "display_name": "DeBERTa Zero-Shot Classification",
        "model_id": CLASSIFIER_MODEL_ID,
        "task": "zero-shot-classification",
        "description": (
            "Compact DeBERTa-v3 NLI model trained across 33 classification datasets for "
            "zero-shot support ticket categorization without task-specific fine-tuning."
        ),
        "hf_url": f"https://huggingface.co/{CLASSIFIER_MODEL_ID}",
    },
    "sentiment": {
        "display_name": "DistilBERT SST-2 Sentiment Analysis",
        "model_id": SENTIMENT_MODEL_ID,
        "task": "sentiment-analysis",
        "description": (
            "Distilled BERT model fine-tuned on Stanford Sentiment Treebank (SST-2) to "
            "score positive and negative emotional polarity in customer messages."
        ),
        "hf_url": f"https://huggingface.co/{SENTIMENT_MODEL_ID}",
    },
}

# Execution device configuration: "cpu" is the reliable default; set ALLOW_CUDA=True for GPU
DEFAULT_DEVICE = "cpu"
ALLOW_CUDA = False

# Candidate ticket categories
CATEGORIES = [
    "Billing/Payment",
    "Delivery/Shipping",
    "Technical Issue",
    "Refund/Return",
    "Account/Login",
    "General Inquiry",
]

# Configurable category-to-department mapping
DEPARTMENT_MAP = {
    "Billing/Payment": "Finance",
    "Delivery/Shipping": "Logistics",
    "Technical Issue": "Technical Support",
    "Refund/Return": "Returns Team",
    "Account/Login": "Account Support",
    "General Inquiry": "General Support",
}

TICKET_STATUSES = ["New", "In Progress", "Resolved"]
PRIORITY_LEVELS = ["High", "Medium", "Low"]
HUMAN_REVIEW_STATUSES = ["NEEDS_REVIEW", "AUTO_APPROVED", "REVIEWED"]

# Input validation bounds
MIN_MESSAGE_LENGTH = 5
MAX_MESSAGE_LENGTH = 2000

# Confidence-based human review thresholds (model scores are uncalibrated)
REVIEW_SCORE_THRESHOLD = 0.45
REVIEW_MARGIN_THRESHOLD = 0.10

# Urgency indicators for priority rules (negative sentiment alone never triggers High)
HIGH_URGENCY_KEYWORDS = (
    "outage",
    "system down",
    "locked out",
    "unauthorized",
    "fraud",
    "charged twice",
    "double charge",
    "urgent",
    "immediately",
    "cannot login",
    "can't login",
    "data loss",
)

MEDIUM_URGENCY_KEYWORDS = (
    "delayed",
    "stuck",
    "refund",
    "broken",
    "crash",
    "error",
    "failed",
    "not working",
    "missing",
)
