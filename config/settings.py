"""Centralized configuration for Swapdel backend, AI orchestration, and UI metadata."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "swapdel.db"

# Pretrained Hugging Face model IDs
CLASSIFIER_MODEL_ID = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
# Upgraded from distilbert-base-uncased-finetuned-sst-2-english (binary) after dev evaluation
SENTIMENT_MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_VERSION = "v2"

# Multilingual Hugging Face model IDs (Hindi & Marathi support)
MULTILINGUAL_CLASSIFIER_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MULTILINGUAL_EMBEDDING_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MULTILINGUAL_EMBEDDING_VERSION = "ml-v1"
TRANSLATION_MODEL_ID = "Helsinki-NLP/opus-mt-mul-en"

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
}

MODEL_METADATA = {
    "classification": {
        "display_name": "DeBERTa Zero-Shot Classification (EN)",
        "model_id": CLASSIFIER_MODEL_ID,
        "task": "zero-shot-classification",
        "description": (
            "Compact DeBERTa-v3 NLI model for English support ticket categorization with "
            "descriptive intent hypotheses and an Other/Uncertain fallback."
        ),
        "hf_url": f"https://huggingface.co/{CLASSIFIER_MODEL_ID}",
    },
    "sentiment": {
        "display_name": "CardiffNLP RoBERTa 3-Class Sentiment (EN)",
        "model_id": SENTIMENT_MODEL_ID,
        "task": "sentiment-analysis",
        "description": (
            "English RoBERTa-base sentiment classifier supporting Positive, Neutral, and Negative "
            "polarity (CC-BY-4.0)."
        ),
        "hf_url": f"https://huggingface.co/{SENTIMENT_MODEL_ID}",
    },
    "embedding": {
        "display_name": "MiniLM-L6-v2 Sentence Embeddings (EN)",
        "model_id": EMBEDDING_MODEL_ID,
        "task": "sentence-embedding",
        "description": (
            "Lightweight 384-d English sentence embedding model (Apache-2.0, ~87 MB) for "
            "semantic duplicate ticket detection."
        ),
        "hf_url": f"https://huggingface.co/{EMBEDDING_MODEL_ID}",
    },
    "multilingual_classifier": {
        "display_name": "mDeBERTa-v3 Multilingual NLI (HI / MR)",
        "model_id": MULTILINGUAL_CLASSIFIER_MODEL_ID,
        "task": "zero-shot-classification",
        "description": (
            "Multilingual DeBERTa-v3 model (MIT, CC100 + XNLI) used for zero-shot classification "
            "and 3-class sentiment scoring on Hindi and Marathi customer tickets."
        ),
        "hf_url": f"https://huggingface.co/{MULTILINGUAL_CLASSIFIER_MODEL_ID}",
    },
    "multilingual_embedding": {
        "display_name": "Multilingual MiniLM-L12 Embeddings (EN / HI / MR)",
        "model_id": MULTILINGUAL_EMBEDDING_MODEL_ID,
        "task": "sentence-embedding",
        "description": (
            "50+ language 384-d embedding model (Apache-2.0, ~118M params) enabling duplicate "
            "detection across Hindi, Marathi, and English."
        ),
        "hf_url": f"https://huggingface.co/{MULTILINGUAL_EMBEDDING_MODEL_ID}",
    },
    "translator": {
        "display_name": "OPUS-MT Multilingual → English Translator",
        "model_id": TRANSLATION_MODEL_ID,
        "task": "translation",
        "description": (
            "Optional MarianMT translator (CC-BY-4.0, ~300 MB) generating English agent translations "
            "while preserving original Hindi/Marathi messages."
        ),
        "hf_url": f"https://huggingface.co/{TRANSLATION_MODEL_ID}",
    },
}

# Execution device configuration: "cpu" is the reliable default; set ALLOW_CUDA=True for GPU
DEFAULT_DEVICE = "cpu"
ALLOW_CUDA = False

# Candidate ticket categories & descriptive NLI hypotheses
CATEGORIES = [
    "Billing/Payment",
    "Delivery/Shipping",
    "Technical Issue",
    "Refund/Return",
    "Account/Login",
    "General Inquiry",
]

UNCERTAIN_CATEGORY = "Other/Uncertain"
ALL_CATEGORIES = CATEGORIES + [UNCERTAIN_CATEGORY]

CLASSIFICATION_HYPOTHESIS_TEMPLATE = "This customer message is about {}."
CATEGORY_HYPOTHESES = {
    "a billing, payment, or invoice matter": "Billing/Payment",
    "a package delivery, shipping, or parcel tracking matter": "Delivery/Shipping",
    "a software bug, crash, or technical system issue": "Technical Issue",
    "requesting a product return or monetary refund": "Refund/Return",
    "account login, password recovery, or access permissions": "Account/Login",
    "asking a general question about company policy, pricing, or service options": "General Inquiry",
    "an ambiguous greeting or off-topic message with no support request": UNCERTAIN_CATEGORY,
}

# Configurable category-to-department mapping
DEPARTMENT_MAP = {
    "Billing/Payment": "Finance",
    "Delivery/Shipping": "Logistics",
    "Technical Issue": "Technical Support",
    "Refund/Return": "Returns Team",
    "Account/Login": "Account Support",
    "General Inquiry": "General Support",
    UNCERTAIN_CATEGORY: "General Support",
}

TICKET_STATUSES = ["New", "In Progress", "Resolved"]
PRIORITY_LEVELS = ["High", "Medium", "Low"]
HUMAN_REVIEW_STATUSES = ["NEEDS_REVIEW", "AUTO_APPROVED", "REVIEWED"]

# Input validation bounds
MIN_MESSAGE_LENGTH = 5
MAX_MESSAGE_LENGTH = 2000

# Confidence-based human review and uncertainty thresholds (raw model scores are uncalibrated)
UNCERTAIN_SCORE_THRESHOLD = 0.35
MULTILINGUAL_UNCERTAIN_SCORE_THRESHOLD = 0.22
REVIEW_SCORE_THRESHOLD = 0.45
REVIEW_MARGIN_THRESHOLD = 0.10

# Semantic duplicate detection settings (cosine similarity is geometric, not a probability)
SIMILARITY_THRESHOLD = 0.50
TOP_SIMILAR_LIMIT = 5
DUPLICATE_RELATION_STATUSES = ["UNCHECKED", "CONFIRMED_DUPLICATE", "NOT_DUPLICATE"]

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
