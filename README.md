# Swapdel

**Every customer message. Routed intelligently.**

Swapdel is an AI-powered customer support classification and intelligent ticket-routing application built to demonstrate practical Hugging Face model orchestration, lazy loading, inference optimization, business-rule integration, and live observability.

---

## Problem Statement

Customer support teams receive high volumes of unstructured complaints and inquiries across billing, logistics, technical issues, returns, and account access. Manual triage delays response times, while naive sentiment-only automation over-escalates benign complaints. Swapdel solves this by combining zero-shot classification, sentiment polarity scoring, and transparent business rules into a single auditable pipeline.

---

## Key Features

- **Dual-Model + Embedding Orchestration:** Combines zero-shot classification (`MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` with descriptive intent hypotheses + `Other/Uncertain` fallback), 3-class sentiment analysis (`cardiffnlp/twitter-roberta-base-sentiment-latest`), and semantic duplicate detection (`sentence-transformers/all-MiniLM-L6-v2` 384-d cosine similarity).
- **Centralized `ModelManager`:** Lazy model initialization, `@st.cache_resource` persistence across Streamlit reruns, CPU default execution, optional CUDA support with automatic CPU fallback, and separate load/inference latency tracking.
- **Business Rules Engine:** Maps categories to support departments, computes `High` / `Medium` / `Low` priority from urgency indicators and issue context (negative sentiment alone never forces `High` priority), and flags uncertain classifications (`NEEDS_REVIEW`) when top-1 score or top-2 margin falls below configurable thresholds.
- **SLA & Urgency Intelligence (`core/business_rules.py`, `core/sla.py`):** Evaluates 8 deterministic urgency dimensions (`Service downtime`, `Data loss`, `Account compromise`, `Repeated transaction failures`, `Business impact`, `Payment failures`, `Delivery delays`, `Explicit customer urgency`) across `Critical`, `High`, `Medium`, and `Low` levels—strictly independent of sentiment—returning extracted evidence, rule vs. model basis, and human-review requirements. Tracks creation timestamps, configurable demonstration SLA targets (`Critical`: `1h`, `High`: `4h`, `Medium`: `24h`, `Low`: `72h`), deadlines, remaining time, escalation status, awaiting-response counts, and department-wise SLA performance.
- **SQLite Persistence & Telemetry:** Stores tickets, manual overrides, and per-model `SUCCESS`/`FAILED` inference events using Python's built-in `sqlite3`.
- **Multilingual Support (`en`, `hi`, `mr`):** Automatic language detection ([core/language_detector.py](core/language_detector.py)), language-aware model selection (`DeBERTa` + `CardiffNLP RoBERTa` + `all-MiniLM-L6-v2` for English; `mDeBERTa-v3-base-mnli-xnli` + `paraphrase-multilingual-MiniLM-L12-v2` for Hindi & Marathi), optional English translation (`Helsinki-NLP/opus-mt-mul-en`) preserving original messages, and explicit rejection of unsupported languages.
- **Knowledge Base Intelligence (`core/knowledge_base.py`, `ui/knowledge_base_page.py`):** Authorized upload of `.txt`, `.md`, and `.csv` FAQ documents, section/paragraph chunking, `all-MiniLM-L6-v2` embedding caching, top-3 cosine similarity solution retrieval (`KB_MIN_SIMILARITY_THRESHOLD = 0.25`, `KB_RELIABLE_THRESHOLD = 0.35`), re-indexing/deletion, and strictly grounded draft responses with source citations and insufficient-information flags (never auto-sent).
- **Minimalist AI SaaS UI (7 Pages):** `Overview`, `New Ticket`, `Ticket Queue` (with HITL review & KB suggestions), `Knowledge Base`, `Model Registry`, `Model Monitor`, and `Model Lab`.
- **Model Lab Benchmarking (`core/model_lab.py`, `ui/model_lab.py`):** Side-by-side comparison of compatible Hugging Face models on held-out test sets (`evaluation/lab_dataset.py`), measuring cold-start load, cold 1st inference, warm avg/p95 latency, model weights memory, Accuracy, Precision, Recall, Macro F1, confusion matrices, and CSV export—isolated from production models.

---

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (app.py + ui/)"] --> Service["TicketService (services/ticket_service.py)"]
    Service --> Analyzer["TicketAnalyzer (core/ticket_analyzer.py)"]
    Service --> KB["KnowledgeBaseEngine (core/knowledge_base.py)"]
    Analyzer --> Router["ModelRouter (core/model_router.py)"]
    Router --> Manager["ModelManager (core/model_manager.py)"]
    KB --> Manager
    Manager --> DeBERTa["DeBERTa Zero-Shot Classifier"]
    Manager --> DistilBERT["Sentiment & Embedding Models"]
    Analyzer --> Rules["Business Rules (core/business_rules.py)"]
    Service --> DB[("SQLiteStore (data/swapdel.db)")]
```

---

## Folder Structure

```text
Swapdel/
├── AGENTS.md                   # Project requirements & engineering conventions
├── README.md                   # Project documentation
├── .gitignore
├── requirements.txt
├── app.py                      # Streamlit entrypoint
├── config/
│   ├── __init__.py
│   └── settings.py             # Model IDs, category/department map, thresholds
├── core/
│   ├── __init__.py
│   ├── business_rules.py       # Department mapping, 8-dimension urgency & review rules
│   ├── sla.py                  # Configurable SLA targets, deadlines & department metrics
│   ├── model_manager.py        # Lazy loading, caching, CPU/CUDA fallback
│   ├── model_router.py         # Task-to-model routing
│   ├── ticket_analyzer.py      # End-to-end analysis orchestration
│   ├── model_lab.py            # Side-by-side benchmarking & CSV export
│   ├── similarity.py           # Cosine similarity & top-K duplicate ranking
│   ├── knowledge_base.py       # TXT/MD/CSV parsing, KB caching & grounded drafting
│   └── language_detector.py    # EN / HI / MR detection & unsupported guard
├── evaluation/
│   ├── dev_dataset.py          # Phase 4 dev evaluation set (n=28)
│   ├── lab_dataset.py          # Held-out Model Lab test set (n=21)
│   ├── multilingual_dataset.py # EN / HI / MR evaluation set (n=21)
│   ├── metrics.py              # Accuracy, Precision, Recall, Macro F1, Confusion Matrix
│   └── benchmark.py            # CLI benchmark runner
├── database/
│   ├── __init__.py
│   └── sqlite_store.py         # SQLite persistence & inference event logs
├── services/
│   ├── __init__.py
│   └── ticket_service.py       # Ticket CRUD, overrides, registry & metrics API
├── ui/
│   ├── __init__.py
│   ├── styles.py               # Light-mode AI SaaS CSS
│   ├── components.py           # Navigation, pipeline visualizer, result cards
│   ├── dashboard.py            # Overview page
│   ├── new_ticket.py           # Dedicated New Ticket submission page
│   ├── ticket_queue.py         # Search, filters, details & manual overrides
│   ├── model_registry_page.py  # Live model state, load/unload controls
│   ├── model_monitor.py        # Telemetry charts & inference execution logs
│   ├── knowledge_base_page.py  # Authorized KB uploads, inspect, delete & re-index
│   └── model_lab.py            # Model Lab comparison & benchmarking UI
├── data/
│   └── swapdel.db              # Auto-created at runtime (gitignored)
└── tests/
    ├── test_business_rules.py
    ├── test_knowledge_base.py
    ├── test_sla_urgency.py
    ├── test_model_manager.py
    ├── test_model_router.py
    └── test_ticket_service.py
```

---

## Technology Stack

- **UI:** Streamlit, Custom CSS
- **AI / ML:** Hugging Face `transformers`, PyTorch (`torch`), `sentencepiece`
- **Data & Persistence:** Python `sqlite3`, `pandas`
- **Testing:** `pytest`

---

## Hugging Face Models

| Role | Model ID | Output |
| :--- | :--- | :--- |
| Zero-Shot Classification | `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` | Top category (`6` support categories or `Other/Uncertain` below `0.35`) + uncalibrated scores |
| Sentiment Analysis | `cardiffnlp/twitter-roberta-base-sentiment-latest` | `POSITIVE` / `NEUTRAL` / `NEGATIVE` + all 3 polarity scores (`CC-BY-4.0`) |
| Sentence Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 384-d L2-normalized vectors (`Apache-2.0`, `~86.6 MB`) for top-5 semantic duplicate detection |
| Multilingual Classifier & Sentiment (`hi`, `mr`) | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | Multilingual NLI zero-shot classification & 3-class sentiment (`MIT`, `~279M` params) |
| Multilingual Embeddings (`en`, `hi`, `mr`) | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Cross-lingual 384-d embeddings (`Apache-2.0`, `~118M` params) |
| Optional Agent Translation (`hi`/`mr` → `en`) | `Helsinki-NLP/opus-mt-mul-en` | Optional MarianMT English translation (`CC-BY-4.0`, `~300 MB`); never overwrites original text |

### Phase 4 Model Evaluation Summary (`evaluation/dev_dataset.py`, `n=28` Dev Eval Set)
> **Note:** `DEV_EVAL_DATASET` is a curated development evaluation dataset, not a production benchmark.

- **Sentiment Upgrade:** Replaced `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (binary; Accuracy `0.607`, Macro F1 `0.513`, Neutral F1 `0.000`) with `cardiffnlp/twitter-roberta-base-sentiment-latest` (3-class; Accuracy `0.929`, Macro F1 `0.939`, Neutral F1 `0.900`, avg CPU latency `77.2 ms`).
- **Zero-Shot Classification Refinement:** Kept `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` and added descriptive intent hypotheses (`CATEGORY_HYPOTHESES`) plus an `Other/Uncertain` fallback threshold (`< 0.35`), improving dev Accuracy from `0.750` to `0.929` and Macro F1 from `0.692` to `0.927`.

### How Model Routing Works

1. `TicketAnalyzer.analyze()` validates message length (`5`–`2000` characters).
2. `ModelRouter` dispatches `"classification"` and `"sentiment"` tasks to `ModelManager`.
3. `ModelManager` lazily loads each model on first request on CPU (or CUDA if `ALLOW_CUDA = True` in `config/settings.py`, falling back to CPU on GPU errors) and caches pipelines in memory.
4. `evaluate_business_rules()` assigns the target department (`Finance`, `Logistics`, `Technical Support`, `Returns Team`, `Account Support`, `General Support`), computes priority, and sets `NEEDS_REVIEW` if the top score `< 0.45` or top-2 margin `< 0.10`.
5. `TicketService` persists the ticket and logs per-model inference latency to SQLite.

### Phase 11 Model Lab Held-Out Benchmark (`evaluation/lab_dataset.py`, `n=21`, CPU)
| Model | Cold Load | Cold 1st Inf | Warm Avg Inf | Weights Memory | Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | `11,192.8 ms` | `58.3 ms` | `71.3 ms` | `475.5 MB` | `0.9524` | `0.9522` |
| `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | `563.2 ms` | `28.9 ms` | `29.9 ms` | `255.4 MB` | `0.5238` | `0.4848` |

### Phase 13 Multilingual Evaluation (`evaluation/multilingual_dataset.py`, `n=21`, CPU)
| Language | Models Used | Avg Latency | Category Acc | Sentiment Acc / Macro F1 |
| :--- | :--- | :--- | :--- | :--- |
| English (`en`, `n=7`) | `deberta-v3-xsmall` + `twitter-roberta-base` | `2,675.5 ms` | `1.000` (`7/7`) | `1.000` (`7/7`) / `1.000` |
| Hindi (`hi`, `n=7`) | `mDeBERTa-v3-base-mnli-xnli` | `10,411.8 ms` | `0.857` (`6/7`) | `1.000` (`7/7`) / `1.000` |
| Marathi (`mr`, `n=7`) | `mDeBERTa-v3-base-mnli-xnli` | `10,218.5 ms` | `0.571` (`4/7`) | `0.857` (`6/7`) / `0.852` |

> **Known Multilingual Limitation:** Marathi is not in the XNLI training split of `mDeBERTa-v3-base-mnli-xnli` (relying on CC100 cross-lingual transfer), yielding lower classification accuracy (`0.571`) than Hindi (`0.857`) and English (`1.000`). Unsupported languages are explicitly blocked by `detect_language()`.

---

## Installation & Windows Setup

```powershell
# 1. Clone or open the repository directory
cd "D:\PERSONAL PROJECTS\Swapdel"

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt
```

---

## How to Run

### Launch the Streamlit Application
```powershell
python -m streamlit run app.py
```

### Run the Unit Test Suite & Evaluation Benchmark
```powershell
python -m pytest -q
python evaluation/benchmark.py
```

---

## Sample Inputs

- **Billing:** `"My payment was deducted twice for the same order."` → `Billing/Payment` → `Finance`
- **Delivery:** `"My package has not arrived even though the estimated delivery date has passed."` → `Delivery/Shipping` → `Logistics`
- **Technical:** `"The application crashes whenever I try to log into my account."` → `Technical Issue` → `Technical Support` (flagged `NEEDS_REVIEW` due to narrow margin with `Account/Login`)
- **Refund:** `"I received a damaged product and want a refund."` → `Refund/Return` → `Returns Team`
- **Account:** `"I forgot my password and cannot access my account."` → `Account/Login` → `Account Support`
- **General:** `"Can you tell me about your return policy?"` → Note: zero-shot NLI may route policy questions about returns to `Refund/Return` rather than `General Inquiry`

---

## Screenshots

- *Add screenshots of Overview, New Ticket, Ticket Queue, Model Registry, and Model Monitor after running locally (`docs/screenshots/`).*

---

## Deployment Notes (Streamlit Community Cloud)

- **Entry point:** `app.py`
- **Dependencies:** `requirements.txt` (includes `sentencepiece` required by DeBERTa-v3 tokenizers).
- **Paths & Initialization:** All paths in `config/settings.py` use `pathlib.Path` relative to the project root, and `SQLiteStore` automatically creates `data/` and initializes tables on startup.
- **Model Downloads:** On first run in a fresh container, Hugging Face downloads weights from the Hub (~300–500 MB total), causing initial cold-start latency (~15–70s depending on network and CPU).
- **Ephemeral Storage Limitation:** Streamlit Community Cloud uses an ephemeral filesystem; `data/swapdel.db` resets whenever the app container restarts or redeploys. For persistent multi-session storage in production, replace `SQLiteStore` with an external database (e.g., PostgreSQL / Supabase).

---

## Limitations & Future Improvements

### Known Limitations
- **Uncalibrated Model Scores:** Zero-shot and SST-2 scores are raw model outputs, not calibrated probabilities.
- **Binary Sentiment Model:** `distilbert-base-uncased-finetuned-sst-2-english` has no `NEUTRAL` class, so neutral questions (e.g., *"Can you tell me about your return policy?"*) can be scored as `NEGATIVE`.
- **Policy-Question Overlap:** Zero-shot NLI matches keywords like *"return policy"* strongly to `Refund/Return` instead of `General Inquiry`.
- **CPU Latency:** First-run cold-load and CPU inference take several seconds per message compared to GPU-backed inference.

### Future Improvements
- Add a dedicated `Neutral` / 3-class sentiment model or calibration layer.
- Support PostgreSQL / external storage via `st.secrets` for persistent cloud deployments.
- Add batch CSV ticket import and human-in-the-loop feedback export for fine-tuning.
