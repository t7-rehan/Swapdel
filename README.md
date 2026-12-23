# Swapdel

**Every customer message. Routed intelligently.**

Swapdel is an AI-powered customer support classification and intelligent ticket-routing application built to demonstrate practical Hugging Face model orchestration, lazy loading, inference optimization, business-rule integration, and live observability.

---

## Problem Statement

Customer support teams receive high volumes of unstructured complaints and inquiries across billing, logistics, technical issues, returns, and account access. Manual triage delays response times, while naive sentiment-only automation over-escalates benign complaints. Swapdel solves this by combining zero-shot classification, sentiment polarity scoring, and transparent business rules into a single auditable pipeline.

---

## Key Features

- **Dual-Model + Embedding Orchestration:** Combines zero-shot classification (`MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` with descriptive intent hypotheses + `Other/Uncertain` fallback), 3-class sentiment analysis (`cardiffnlp/twitter-roberta-base-sentiment-latest`), and semantic duplicate detection (`sentence-transformers/all-MiniLM-L6-v2` 384-d cosine similarity).
- **Centralized `ModelManager` (`core/model_manager.py`):** Per-model thread locking to prevent duplicate concurrent initialization, bounded inference semaphore concurrency control (`MAX_CONCURRENT_INFERENCES = 2`), lazy initialization, resource checks for experimental Model Lab checkpoints (`1500 MB` limit, `600 MB` warning), memory-reclaiming unload (`gc.collect()`), CPU default execution, and CUDA OOM fallback.
- **Business Rules Engine:** Maps categories to support departments and flags uncertain classifications (`NEEDS_REVIEW`) when top-1 score or top-2 margin falls below configurable thresholds.
- **SLA & Urgency Intelligence (`core/business_rules.py`, `core/sla.py`):** Evaluates 8 deterministic urgency dimensions (`Service downtime`, `Data loss`, `Account compromise`, `Repeated transaction failures`, `Business impact`, `Payment failures`, `Delivery delays`, `Explicit customer urgency`) across `Critical`, `High`, `Medium`, and `Low` levels—strictly independent of sentiment—returning extracted evidence, rule vs. model basis, and human-review requirements. Tracks creation timestamps, configurable demonstration SLA targets (`Critical`: `1h`, `High`: `4h`, `Medium`: `24h`, `Low`: `72h`), deadlines, remaining time, escalation status, awaiting-response counts, and department-wise SLA performance.
- **SQLite Persistence & Telemetry:** Stores tickets, DB-level `LIMIT`/`OFFSET` paginated listings, manual overrides, and per-model `SUCCESS`/`FAILED` inference events using Python's built-in `sqlite3`.
- **Multilingual Support (`en`, `hi`, `mr`):** Script and lexical detection ([core/language_detector.py](core/language_detector.py)) covering English, Devanagari Hindi/Marathi, Romanized Hindi/Marathi, and mixed/code-switched inputs, requesting manual language selection instead of defaulting ambiguous Latin text blindly to English; routes `hi`/`mr` to `mDeBERTa-v3-base-mnli-xnli` + `paraphrase-multilingual-MiniLM-L12-v2`, offers optional English translation (`Helsinki-NLP/opus-mt-mul-en`) preserving original messages, and blocks unsupported scripts.
- **Knowledge Base Intelligence (`core/knowledge_base.py`, `ui/knowledge_base_page.py`, `core/auth.py`):** Environment-backed KB admin authentication (`SWAPDEL_KB_ADMIN_KEY`, failing closed in hosted/public deployments while clearly marking unconfigured local sessions as unauthenticated local-only mode), `.txt`/`.md`/`.csv` upload, chunking, `all-MiniLM-L6-v2` embedding caching, top-3 retrieval, and strictly grounded drafts with source citations and insufficiency flags (never auto-sent).
- **Bulk CSV Processing & Background Job Queue (`core/bulk_processor.py`, `core/bulk_jobs.py`, `ui/bulk_upload.py`):** Streaming UTF-8 CSV validation (up to `10 MB` / `2,000` rows), non-blocking `ThreadPoolExecutor` background job queue (`BULK_JOB_MAX_WORKERS = 2`) with unique job IDs and SQLite state (`Queued`, `Running`, `Completed`, `Failed`, `Cancelled`), cached model reuse + bounded inference concurrency across jobs, cooperative cancellation, row-level failure isolation, failed-row retries without duplicate processing (`source_row_hash`), live progress/latency tracking, distributions, and downloadable CSV results.
- **REST API & Webhook Integration (`api/`, `core/webhooks.py`):** FastAPI service sharing the exact same `TicketService`, `ModelManager`, `business_rules`, and SQLite store—exposing `POST /api/tickets`, `GET /api/tickets`, `GET /api/tickets/{ticket_id}`, `PATCH /api/tickets/{ticket_id}`, `GET /api/models`, and `GET /api/health` behind environment-variable API key auth (`SWAPDEL_API_KEY` / `SWAPDEL_API_KEYS`), request-size guards, sliding-window rate limiting, OpenAPI docs (`/docs`), and HMAC-signed outgoing webhooks (`ticket.created`, `ticket.high_priority`, `ticket.needs_review`, `ticket.status_changed`) with bounded retries and SQLite delivery logs.
- **Dynamic Model Routing & Routing Dashboard (`core/dynamic_routing.py`, `core/model_router.py`, `ui/model_monitor.py`):** Dynamically selects candidate models per task and language using measured evaluation metrics (never invented scores), runtime latency/failure history from SQLite, hardware RAM/CUDA state, and user-selectable strategies (`Balanced`, `Accuracy First`, `Speed First`, `Resource Efficient`), with automatic fallback execution and a live Model Routing Dashboard displaying selected/alternative models, selection reasons, latency, and fallback events.
- **Hugging Face Model Explorer (`core/hub_explorer.py`, `ui/model_explorer.py`, `ui/model_registry_page.py`):** Searches public Hugging Face Hub models via `HfApi` with TTL metadata caching and filtering (task, size, language, license, downloads, framework), enforces supported transformer architectures + `trust_remote_code=False`, requires explicit download confirmation with estimated RAM/size warnings, and supports direct registration, Model Lab handoff, compatibility probes, and controlled inference tests.
- **AI Model Playground (`core/playground.py`, `ui/playground.py`):** Standalone developer sandbox (`Model Playground` page) reusing `ModelManager` to run arbitrary text with task-specific parameters (`candidate_labels`, `hypothesis_template`, `multi_label`, `return_all_scores`, `max_new_tokens`), inspect separate cold-load vs. inference latency, device, revision, and weights footprint, compare two compatible models side-by-side, and replay/export/clear session experiments without touching support queues or production slots.
- **Human-in-the-Loop, AI Explainability & Append-Only Audit Trail (`core/explainability.py`, `database/sqlite_store.py`, `ui/ticket_queue.py`):** Captures model-native leave-one-span-out occlusion supporting text, alternative categories, uncalibrated confidence margins, and human-review gate explanations without fabricating heuristic claims; persists an append-only SQLite audit log (`ticket_audit_events` protected by update/delete triggers) tracking ticket creation, original AI predictions, routing, priority/status/department changes, human corrections, review decisions, actors, and UTC timestamps rendered chronologically in an expandable Ticket Activity Timeline.
- **Model Lab Benchmarking & Regression Gate (`core/model_lab.py`, `core/versioning.py`, `ui/model_lab.py`, `ui/model_registry_page.py`):** Side-by-side comparison of Hugging Face checkpoints, immutable commit revisions, and threshold/template configs (`Macro F1`, `Accuracy`, confusion matrices, and latency), generating persisted Markdown/JSON regression reports, warning when a candidate degrades metrics/latency, preserving historical `model_versions` records (`ACTIVE` / `ARCHIVED` / `CANDIDATE` / `REJECTED`), storing per-inference config snapshots + `config_hash`, and requiring explicit human approval (plus regression acknowledgment) before promotion.

---

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (app.py + ui/)"] --> Service["TicketService (services/ticket_service.py)"]
    API["FastAPI REST API (api/app.py)"] --> Service
    Service --> Analyzer["TicketAnalyzer (core/ticket_analyzer.py)"]
    Service --> KB["KnowledgeBaseEngine (core/knowledge_base.py)"]
    Service --> Hooks["WebhookDispatcher (core/webhooks.py)"]
    Analyzer --> Router["ModelRouter (core/model_router.py)"]
    Router --> Manager["ModelManager (core/model_manager.py)"]
    KB --> Manager
    Manager --> DeBERTa["DeBERTa Zero-Shot & mDeBERTa"]
    Manager --> Sentiment["RoBERTa Sentiment & MiniLM Embeddings"]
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
├── api/
│   ├── __init__.py
│   ├── app.py                  # FastAPI entrypoint & 6 REST endpoints
│   ├── schemas.py              # Pydantic request/response schemas & OpenAPI examples
│   └── security.py             # API key auth, rate limiter & request size limit
├── config/
│   ├── __init__.py
│   └── settings.py             # Model IDs, category/department map, thresholds
├── core/
│   ├── __init__.py
│   ├── auth.py                 # Env-backed KB admin access control & hosted guard
│   ├── business_rules.py       # Department mapping, 8-dimension urgency & review rules
│   ├── explainability.py       # Model-native span occlusion & human-review explanations
│   ├── sla.py                  # Configurable SLA targets, deadlines & department metrics
│   ├── webhooks.py             # Outgoing webhooks with retries & SQLite logs
│   ├── model_manager.py        # Thread-locked lazy loading, resource caps & CPU/CUDA fallback
│   ├── dynamic_routing.py      # Dynamic strategy scoring, hardware/failure guards & fallbacks
│   ├── hub_explorer.py         # Safe HF Hub discovery, TTL cache, filters & controlled tests
│   ├── model_router.py         # Strategy-aware task & fallback model router
│   ├── ticket_analyzer.py      # End-to-end analysis orchestration
│   ├── versioning.py           # Revision pinning, config snapshots & regression gating
│   ├── bulk_jobs.py            # Non-blocking background CSV job queue, cancel & retries
│   ├── bulk_processor.py       # Streaming CSV validation, batch processing & export
│   ├── model_lab.py            # Side-by-side benchmarking & CSV export
│   ├── playground.py           # Standalone Model Playground engine & experiment export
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
│   ├── bulk_upload.py          # Non-blocking background CSV jobs, live progress & retries
│   ├── ticket_queue.py         # Search, filters, details & manual overrides
│   ├── model_registry_page.py  # Live model state, load/unload & HF Explorer integration
│   ├── model_explorer.py       # Public HF Hub search, safety guards & controlled test UI
│   ├── model_monitor.py        # Model Routing Dashboard, latency telemetry & fallback logs
│   ├── knowledge_base_page.py  # Env-protected KB uploads, inspect, delete & re-index
│   ├── model_lab.py            # Model Lab comparison & benchmarking UI
│   └── playground.py           # Developer AI Model Playground & side-by-side compare UI
├── scripts/
│   └── seed_sample_db.py       # Sanitized synthetic SQLite demo database generator
├── data/
│   └── swapdel.db              # Auto-created at runtime (gitignored)
└── tests/
    ├── test_api_webhooks.py
    ├── test_bulk_jobs.py
    ├── test_business_rules.py
    ├── test_dynamic_routing.py
    ├── test_explainability_audit.py
    ├── test_hub_explorer.py
    ├── test_bulk_processing.py
    ├── test_knowledge_base.py
    ├── test_phase18_audit.py
    ├── test_sla_urgency.py
    ├── test_model_manager.py
    ├── test_model_router.py
    ├── test_multilingual.py
    ├── test_playground.py
    ├── test_similarity.py
    ├── test_ticket_service.py
    ├── test_ui_html.py
    └── test_versioning_reproducibility.py
```

---

## Technology Stack

- **UI & API:** Streamlit, Custom CSS, FastAPI, Uvicorn, HTTPX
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

### Evaluation Datasets vs. Held-Out Benchmarks (Important Distinction)

Swapdel separates development tuning sets from held-out comparisons. All figures below come from small offline CPU runs (`n = 21` to `n = 28`) and are **not** production SLA benchmarks:

1. **Development Evaluation (`evaluation/dev_dataset.py`, `n=28` Dev Eval Set — used during development tuning):**
   - **Sentiment Upgrade:** Replaced the legacy binary `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (dev Accuracy `0.607`, Macro F1 `0.513`, Neutral F1 `0.000`) with 3-class `cardiffnlp/twitter-roberta-base-sentiment-latest` (dev Accuracy `0.929`, Macro F1 `0.939`, Neutral F1 `0.900`, avg CPU latency `77.2 ms`).
   - **Zero-Shot Hypotheses & Fallback:** Added descriptive NLI hypotheses (`CATEGORY_HYPOTHESES`) and `< 0.35` `Other/Uncertain` gating on `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33`, improving dev Accuracy from `0.750` to `0.929` and Macro F1 from `0.692` to `0.927`.
2. **Model Lab Held-Out Comparison (`evaluation/lab_dataset.py`, `n=21`, CPU):**
| Model | Cold Load | Cold 1st Inf | Warm Avg Inf | Weights Memory | Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | `11,192.8 ms` | `58.3 ms` | `71.3 ms` | `475.5 MB` | `0.9524` | `0.9522` |
| `distilbert/distilbert-base-uncased-finetuned-sst-2-english` *(Lab baseline only)* | `563.2 ms` | `28.9 ms` | `29.9 ms` | `255.4 MB` | `0.5238` | `0.4848` |

3. **Multilingual Development Evaluation (`evaluation/multilingual_dataset.py`, `n=21`, CPU):**
| Language | Models Used | Avg Latency | Category Acc | Sentiment Acc / Macro F1 |
| :--- | :--- | :--- | :--- | :--- |
| English (`en`, `n=7`) | `deberta-v3-xsmall` + `twitter-roberta-base` | `2,675.5 ms` | `1.000` (`7/7`) | `1.000` (`7/7`) / `1.000` |
| Hindi (`hi`, `n=7`) | `mDeBERTa-v3-base-mnli-xnli` | `10,411.8 ms` | `0.857` (`6/7`) | `1.000` (`7/7`) / `1.000` |
| Marathi (`mr`, `n=7`) | `mDeBERTa-v3-base-mnli-xnli` | `10,218.5 ms` | `0.571` (`4/7`) | `0.857` (`6/7`) / `0.852` |

> **Known Multilingual Limitation:** Marathi is not in the XNLI training split of `mDeBERTa-v3-base-mnli-xnli` (relying on CC100 transfer), and Romanized Hindi/Marathi accuracy on NLI checkpoints is lower than native Devanagari text; unsupported scripts and ambiguous Latin text prompt for manual language selection rather than guessing silently.

### How Model Routing Works

1. `TicketAnalyzer.analyze()` validates message length (`5`–`2000` characters) and resolves language via `detect_language()` (or explicit `language_override`).
2. `ModelRouter` selects English models (`deberta-v3-xsmall` + `twitter-roberta-base`) or multilingual models (`mDeBERTa-v3-base-mnli-xnli`), plus optional MarianMT translation (`opus-mt-mul-en`).
3. `ModelManager` enforces per-model initialization locks, concurrency bounds (`MAX_CONCURRENT_INFERENCES = 2`), experimental checkpoint resource limits, and CPU default execution with CUDA fallback.
4. `evaluate_business_rules()` assigns the target department, runs 8-dimension sentiment-independent SLA urgency scoring (`Critical`/`High`/`Medium`/`Low`) with verbatim extracted evidence, and computes human-review flags.
5. `TicketService` persists the ticket and inference logs in SQLite, checks top-5 duplicate embeddings and top-3 KB solutions, and dispatches bounded-retry outgoing webhooks when configured.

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

### Launch the FastAPI REST Service & OpenAPI Docs
```powershell
$env:SWAPDEL_API_KEY = "replace-with-strong-api-key"
# Optional outgoing webhook targets and HMAC signing secret:
# $env:SWAPDEL_WEBHOOK_URLS = "https://example.com/swapdel-webhook"
# $env:SWAPDEL_WEBHOOK_SECRET = "replace-with-webhook-secret"

python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```
Open interactive OpenAPI docs at `http://127.0.0.1:8000/docs`.

#### Example API Requests
```powershell
# 1. Analyze and create a ticket
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/tickets" `
  -Headers @{ "X-API-Key" = $env:SWAPDEL_API_KEY } `
  -ContentType "application/json" `
  -Body '{"message":"My payment was deducted twice for the same order.","external_ticket_id":"ZD-90412","metadata":{"channel":"api"}}'

# 2. Check health & registered models
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/api/health" -Headers @{ "X-API-Key" = $env:SWAPDEL_API_KEY }
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/api/models" -Headers @{ "X-API-Key" = $env:SWAPDEL_API_KEY }
```

### Run Tests & Seed Sanitized Sample Data
```powershell
python -m pytest -q
# Optional: generate a sanitized synthetic demo SQLite DB without private data
python scripts/seed_sample_db.py --db-path data/swapdel_sample.db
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

## Known Limitations & Security Considerations

- **Uncalibrated Model Scores & Policy Overlap:** Zero-shot and RoBERTa scores are raw model outputs, not calibrated probabilities; policy questions mentioning refunds (e.g., *"Can you tell me about your return policy?"*) can overlap heavily with `Refund/Return`.
- **Single-Process Rate Limiting (`api/security.py`):** `SlidingWindowRateLimiter` tracks request counts per process in memory; multi-worker Uvicorn/Gunicorn deployments require a shared external store (e.g., Redis) for global enforcement.
- **KB Authentication in Local Workstations:** Setting `SWAPDEL_KB_ADMIN_KEY` enforces password-verified KB mutations (`SWAPDEL_DEPLOYMENT_ENV=production` fails closed if unset); when omitted locally, the UI explicitly indicates unauthenticated local-only mode.
- **OpenAPI Spec Visibility & SQLite Scaling:** FastAPI `/docs` and `/openapi.json` schemas are browseable without an API key, while all `/api/*` endpoints fail closed without a valid key. SQLite uses DB-level `LIMIT`/`OFFSET` pagination, whereas hosted ephemeral platforms reset local storage on redeploy and high-write multi-worker traffic requires PostgreSQL.
- **CPU Inference Latency & Lexical Bounds:** CPU cold loads and transformer inference take `~0.5–3s` per ticket, and rule/Romanized language lexicons cannot anticipate every novel phrasing.

## Future Improvements

- Externalize rate limiting and database persistence to Redis and PostgreSQL for multi-worker deployments.
- Add human-in-the-loop feedback (`ticket_feedback`) export pipelines for offline supervised LoRA fine-tuning.
- Benchmark neural Romanized Hindi/Marathi classifiers and cross-encoder KB rerankers.
