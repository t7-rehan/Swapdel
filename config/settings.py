"""Centralized configuration for Swapdel backend, AI orchestration, and UI metadata."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.getenv("SWAPDEL_DB_PATH", str(DATA_DIR / "swapdel.db")))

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
        "revision": "main",
        "version_label": "v1.1-deberta-hyps",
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
        "revision": "main",
        "version_label": "v2.0-roberta-3class",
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
        "revision": "main",
        "version_label": f"minilm-{EMBEDDING_MODEL_VERSION}",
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
        "revision": "main",
        "version_label": "v1.0-mdeberta-xnli",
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
        "revision": "main",
        "version_label": f"ml-{MULTILINGUAL_EMBEDDING_VERSION}",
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
        "revision": "main",
        "version_label": "v1.0-opus-mt",
    },
}

# Execution device configuration: "cpu" is the reliable default; set ALLOW_CUDA=True for GPU
DEFAULT_DEVICE = "cpu"
ALLOW_CUDA = False
MAX_CONCURRENT_INFERENCES = 2
EXPERIMENTAL_MODEL_WARN_MB = 600.0
EXPERIMENTAL_MODEL_MAX_MB = 1500.0

# Hugging Face Model Explorer & Architecture Security Guards (trust_remote_code=False enforced)
HUB_EXPLORER_CACHE_TTL_SECONDS = 300
HUB_EXPLORER_DEFAULT_LIMIT = 20
HUB_EXPLORER_MAX_SAMPLE_CHARS = 512
HUB_EXPLORER_TASK_MAP = {
    "zero-shot-classification": "zero-shot-classification",
    "text-classification": "sentiment-analysis",
    "sentiment-analysis": "sentiment-analysis",
    "sentence-similarity": "sentence-embedding",
    "feature-extraction": "sentence-embedding",
    "translation": "translation",
}
SUPPORTED_MODEL_ARCHITECTURES = {
    "zero-shot-classification": (
        "DebertaV2ForSequenceClassification",
        "DebertaForSequenceClassification",
        "RobertaForSequenceClassification",
        "XLMRobertaForSequenceClassification",
        "BertForSequenceClassification",
        "DistilBertForSequenceClassification",
        "ElectraForSequenceClassification",
        "BartForSequenceClassification",
        "CamembertForSequenceClassification",
        "AlbertForSequenceClassification",
        "MPNetForSequenceClassification",
        "MobileBertForSequenceClassification",
    ),
    "sentiment-analysis": (
        "DebertaV2ForSequenceClassification",
        "DebertaForSequenceClassification",
        "RobertaForSequenceClassification",
        "XLMRobertaForSequenceClassification",
        "BertForSequenceClassification",
        "DistilBertForSequenceClassification",
        "ElectraForSequenceClassification",
        "BartForSequenceClassification",
        "CamembertForSequenceClassification",
        "AlbertForSequenceClassification",
        "MPNetForSequenceClassification",
        "MobileBertForSequenceClassification",
    ),
    "sentence-embedding": (
        "BertModel",
        "RobertaModel",
        "XLMRobertaModel",
        "DistilBertModel",
        "DebertaV2Model",
        "DebertaModel",
        "ElectraModel",
        "MPNetModel",
        "CamembertModel",
        "AlbertModel",
        "SentenceTransformer",
    ),
    "translation": (
        "MarianMTModel",
        "FSMTForConditionalGeneration",
        "M2M100ForConditionalGeneration",
        "MBartForConditionalGeneration",
        "T5ForConditionalGeneration",
        "MT5ForConditionalGeneration",
    ),
}

# Dynamic model routing strategies & failure cooldown window
ROUTING_STRATEGIES = (
    "Balanced",
    "Accuracy First",
    "Speed First",
    "Resource Efficient",
)
DEFAULT_ROUTING_STRATEGY = "Balanced"
ROUTING_FAILURE_COOLDOWN_SECONDS = 300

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
PRIORITY_LEVELS = ["Critical", "High", "Medium", "Low"]
PRIORITY_ORDER = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}
HUMAN_REVIEW_STATUSES = ["NEEDS_REVIEW", "AUTO_APPROVED", "REVIEWED"]

# Configurable demonstration SLA response-time targets in hours (not universal standards)
SLA_TARGET_HOURS = {
    "Critical": 1.0,
    "High": 4.0,
    "Medium": 24.0,
    "Low": 72.0,
}
SLA_APPROACHING_RATIO = 0.25
SLA_STATUSES = ["On Track", "Approaching", "Overdue", "Met"]
ESCALATION_STATUSES = ["None", "Recommended", "Escalated"]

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

# Knowledge Base retrieval settings
KB_TOP_K = 3
KB_MIN_SIMILARITY_THRESHOLD = 0.25
KB_RELIABLE_THRESHOLD = 0.35
KB_CHUNK_MAX_CHARS = 480
KB_CHUNK_OVERLAP_CHARS = 60

# Bulk CSV upload & batch processing settings
BULK_DEFAULT_BATCH_SIZE = 25
BULK_MAX_BATCH_SIZE = 200
BULK_MAX_ROWS_PER_UPLOAD = 2000
BULK_MAX_UPLOAD_MB = 10
BULK_JOB_MAX_WORKERS = 2
BULK_JOB_STATUSES = ("Queued", "Running", "Completed", "Failed", "Cancelled")

# REST API & Webhook security/delivery settings (secrets come strictly from env vars)
API_MAX_REQUEST_BYTES = 32_768
API_MAX_METADATA_KEYS = 20
API_MAX_METADATA_BYTES = 4_096
API_RATE_LIMIT_REQUESTS = 60
API_RATE_LIMIT_WINDOW_SECONDS = 60

WEBHOOK_MAX_RETRIES = 3
WEBHOOK_TIMEOUT_SECONDS = 5.0
WEBHOOK_BACKOFF_SECONDS = 0.25
WEBHOOK_EVENT_TYPES = (
    "ticket.created",
    "ticket.high_priority",
    "ticket.needs_review",
    "ticket.status_changed",
)

# Configurable urgency rules across 8 dimensions (sentiment alone never triggers urgency)
URGENCY_SIGNAL_RULES = (
    {
        "dimension": "Service downtime",
        "severity": "Critical",
        "patterns": (
            "complete outage",
            "major outage",
            "service outage",
            "system outage",
            "system down",
            "system is down",
            "service down",
            "service is down",
            "platform down",
            "platform is down",
            "server down",
            "server is down",
            "site is down",
            "app is down",
            "service unavailable",
            "service is unavailable",
            "everything is down",
            "database is down",
            "outage",
        ),
    },
    {
        "dimension": "Data loss",
        "severity": "Critical",
        "patterns": (
            "data loss",
            "lost all data",
            "lost all my data",
            "lost my data",
            "data was wiped",
            "all files deleted",
            "deleted all my",
            "records disappeared",
            "database corrupted",
            "permanently deleted",
        ),
    },
    {
        "dimension": "Account compromise",
        "severity": "Critical",
        "patterns": (
            "account hacked",
            "account was hacked",
            "account compromised",
            "security breach",
            "unauthorized access",
            "unauthorized login",
            "unauthorized transaction",
            "unauthorized withdrawal",
            "unauthorized transfer",
            "stolen credentials",
            "account hijacked",
            "someone broke into",
        ),
    },
    {
        "dimension": "Repeated transaction failures",
        "severity": "Critical",
        "patterns": (
            "repeated transaction failures",
            "repeated payment failures",
            "multiple failed transactions",
            "multiple failed payments",
            "transactions keep failing",
            "payments keep failing",
            "charged multiple times",
            "charged three times",
            "charged 3 times",
            "keep getting charged",
        ),
    },
    {
        "dimension": "Business impact",
        "severity": "Critical",
        "patterns": (
            "blocking all customers",
            "production halted",
            "production down",
            "production is down",
            "losing revenue",
            "company-wide",
            "company wide",
            "entire team locked out",
            "affecting all users",
            "cannot operate business",
            "customers cannot pay",
            "mission critical",
            "production emergency",
        ),
    },
    {
        "dimension": "Account compromise",
        "severity": "High",
        "patterns": (
            "fraud",
            "unauthorized",
            "locked out",
            "cannot login",
            "can't login",
            "cannot log in",
            "can't log in",
            "account suspended",
        ),
    },
    {
        "dimension": "Payment failures",
        "severity": "High",
        "patterns": (
            "charged twice",
            "double charge",
            "deducted twice",
            "billed twice",
            "payment failed",
            "payment failure",
            "transaction failed",
            "checkout failed",
            "card declined",
            "overcharged",
        ),
    },
    {
        "dimension": "Service downtime",
        "severity": "High",
        "patterns": (
            "503 error",
            "500 error",
            "cannot connect to server",
            "unable to access portal",
            "keeps crashing",
        ),
    },
    {
        "dimension": "Explicit customer urgency",
        "severity": "High",
        "patterns": (
            "urgent",
            "urgently",
            "immediately",
            "asap",
            "right away",
            "emergency",
            "critical deadline",
            "time-sensitive",
            "time sensitive",
            "need this fixed now",
        ),
    },
    {
        "dimension": "Business impact",
        "severity": "High",
        "patterns": (
            "business impact",
            "blocking work",
            "blocking our team",
            "team cannot work",
            "client deadline",
            "missing deadline",
        ),
    },
    {
        "dimension": "Delivery delays",
        "severity": "High",
        "patterns": (
            "severely delayed",
            "package lost in transit",
            "missed event deadline",
            "express delivery missed",
        ),
    },
    {
        "dimension": "Delivery delays",
        "severity": "Medium",
        "patterns": (
            "delayed",
            "not arrived",
            "estimated delivery date has passed",
            "passed its estimated delivery",
            "late delivery",
            "stuck in transit",
            "missing package",
            "tracking stalled",
        ),
    },
    {
        "dimension": "Payment failures",
        "severity": "Medium",
        "patterns": (
            "billing discrepancy",
            "refund",
            "invoice mismatch",
        ),
    },
    {
        "dimension": "Service downtime",
        "severity": "Medium",
        "patterns": (
            "broken",
            "crash",
            "crashes",
            "error",
            "failed",
            "not working",
            "stuck",
            "missing",
        ),
    },
)
