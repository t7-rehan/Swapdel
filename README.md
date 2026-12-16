# Swapdel

**Every customer message. Routed intelligently.**

Swapdel is an AI-powered customer support classification and intelligent ticket-routing application built to demonstrate practical Hugging Face model orchestration, lazy loading, inference optimization, business-rule integration, and live observability.

---

## Problem Statement

Customer support teams receive high volumes of unstructured complaints and inquiries across billing, logistics, technical issues, returns, and account access. Manual triage delays response times, while naive sentiment-only automation over-escalates benign complaints. Swapdel solves this by combining zero-shot classification, sentiment polarity scoring, and transparent business rules into a single auditable pipeline.

---

## Key Features

- **Dual-Model AI Orchestration:** Combines zero-shot classification (`MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33`) with sentiment analysis (`distilbert/distilbert-base-uncased-finetuned-sst-2-english`).
- **Centralized `ModelManager`:** Lazy model initialization, `@st.cache_resource` persistence across Streamlit reruns, CPU default execution, optional CUDA support with automatic CPU fallback, and separate load/inference latency tracking.
- **Business Rules Engine:** Maps categories to support departments, computes `High` / `Medium` / `Low` priority from urgency indicators and issue context (negative sentiment alone never forces `High` priority), and flags uncertain classifications (`NEEDS_REVIEW`) when top-1 score or top-2 margin falls below configurable thresholds.
- **SQLite Persistence & Telemetry:** Stores tickets, manual overrides, and per-model `SUCCESS`/`FAILED` inference events using Python's built-in `sqlite3`.
- **5-Page Minimalist AI SaaS UI:** `Overview`, `New Ticket`, `Ticket Queue`, `Model Registry`, and `Model Monitor`.

---

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (app.py + ui/)"] --> Service["TicketService (services/ticket_service.py)"]
    Service --> Analyzer["TicketAnalyzer (core/ticket_analyzer.py)"]
    Analyzer --> Router["ModelRouter (core/model_router.py)"]
    Router --> Manager["ModelManager (core/model_manager.py)"]
    Manager --> DeBERTa["DeBERTa Zero-Shot Classifier"]
    Manager --> DistilBERT["DistilBERT SST-2 Sentiment"]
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
│   ├── business_rules.py       # Department mapping, priority & review rules
│   ├── model_manager.py        # Lazy loading, caching, CPU/CUDA fallback
│   ├── model_router.py         # Task-to-model routing
│   └── ticket_analyzer.py      # End-to-end analysis orchestration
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
│   └── model_monitor.py        # Telemetry charts & inference execution logs
├── data/
│   └── swapdel.db              # Auto-created at runtime (gitignored)
└── tests/
    ├── test_business_rules.py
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
| Zero-Shot Classification | `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` | Top category + uncalibrated scores across 6 labels |
| Sentiment Analysis | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | `POSITIVE` / `NEGATIVE` + both polarity scores |

### How Model Routing Works

1. `TicketAnalyzer.analyze()` validates message length (`5`–`2000` characters).
2. `ModelRouter` dispatches `"classification"` and `"sentiment"` tasks to `ModelManager`.
3. `ModelManager` lazily loads each model on first request on CPU (or CUDA if `ALLOW_CUDA = True` in `config/settings.py`, falling back to CPU on GPU errors) and caches pipelines in memory.
4. `evaluate_business_rules()` assigns the target department (`Finance`, `Logistics`, `Technical Support`, `Returns Team`, `Account Support`, `General Support`), computes priority, and sets `NEEDS_REVIEW` if the top score `< 0.45` or top-2 margin `< 0.10`.
5. `TicketService` persists the ticket and logs per-model inference latency to SQLite.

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

### Run the Unit Test Suite
```powershell
python -m pytest -q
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
