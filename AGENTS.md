# Swapdel — Project Architecture, Requirements & Development Conventions

## 1. Product Overview
- **Name:** Swapdel
- **Tagline:** *Every customer message. Routed intelligently.*
- **Purpose:** AI-powered customer support classification, SLA urgency analysis, duplicate detection, knowledge-base retrieval, bulk CSV processing, REST API + webhook dispatch, and human-in-the-loop ticket routing.

## 2. Production Pretrained Hugging Face Models
No models are trained from scratch. Production routing uses centralized lazy loading, per-model thread locking, concurrency semaphores, and CPU default execution with CUDA OOM fallback (`core/model_manager.py`):
1. **English Zero-Shot Classification:** `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33`
   - Categories: `Billing/Payment`, `Delivery/Shipping`, `Technical Issue`, `Refund/Return`, `Account/Login`, `General Inquiry`, plus `Other/Uncertain` fallback.
2. **English Sentiment Analysis (3-Class):** `cardiffnlp/twitter-roberta-base-sentiment-latest`
   - Outputs `POSITIVE`, `NEUTRAL`, and `NEGATIVE` with uncalibrated model scores. *(Replaced the legacy binary `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, which remains solely as an experimental comparison baseline in Model Lab.)*
3. **English Sentence Embeddings (Duplicates & Knowledge Base):** `sentence-transformers/all-MiniLM-L6-v2`
4. **Multilingual Classifier & Sentiment (`hi`, `mr`):** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`
5. **Multilingual Sentence Embeddings (`hi`, `mr`):** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
6. **Optional Agent Translation (`hi`/`mr` → `en`):** `Helsinki-NLP/opus-mt-mul-en` (preserves original message verbatim)

## 3. Business Logic, SLA & Security
- **Department Mapping:** `Billing/Payment` → `Finance`, `Delivery/Shipping` → `Logistics`, `Technical Issue` → `Technical Support`, `Refund/Return` → `Returns Team`, `Account/Login` → `Account Support`, `General Inquiry` / `Other/Uncertain` → `General Support`.
- **8-Dimension Urgency & SLA System (`core/business_rules.py`, `core/sla.py`):** Evaluates `Critical`, `High`, `Medium`, `Low` priority from extracted rule evidence (`Service downtime`, `Data loss`, `Account compromise`, `Repeated transaction failures`, `Business impact`, `Payment failures`, `Delivery delays`, `Explicit customer urgency`) independently of sentiment.
- **Human-in-the-Loop (HITL) & Promotion Gate:** Flags uncertain classifications (`Other/Uncertain`, low score, narrow top-2 margin) and Critical/ambiguous-urgency tickets; preserves immutable AI outputs alongside human feedback (`ticket_feedback`). Never auto-retrains models or automatically replaces active production models after Model Lab / regression runs without explicit human approval (`approve_and_promote_version`).
- **Language Guard (`core/language_detector.py`):** Supports English, Hindi (Devanagari & Romanized), and Marathi (Devanagari & Romanized), handles mixed/code-switched inputs cleanly, rejects unsupported scripts, and requests manual selection when confidence is low.
- **Access Control & Secrets:** API auth (`SWAPDEL_API_KEY` / `SWAPDEL_API_KEYS`), KB admin auth (`SWAPDEL_KB_ADMIN_KEY` / fail-closed in public/hosted mode), and webhook HMAC signing (`SWAPDEL_WEBHOOK_SECRET`) come exclusively from environment variables.

## 4. Actual Codebase Structure
- `app.py` — Streamlit 9-page frontend (`Overview`, `New Ticket`, `Bulk Upload`, `Ticket Queue`, `Knowledge Base`, `Model Registry`, `Model Monitor`, `Model Lab`, `Model Playground`).
- `api/` — FastAPI REST layer (`app.py`, `schemas.py`, `security.py`) sharing `TicketService`, `ModelManager`, and `SQLiteStore`.
- `config/` — Centralized settings, model metadata, SLA defaults, and thresholds (`settings.py`).
- `core/` — Core AI & rules modules (`auth.py`, `bulk_jobs.py`, `bulk_processor.py`, `business_rules.py`, `dynamic_routing.py`, `explainability.py`, `hub_explorer.py`, `knowledge_base.py`, `language_detector.py`, `model_lab.py`, `model_manager.py`, `model_router.py`, `playground.py`, `similarity.py`, `sla.py`, `ticket_analyzer.py`, `versioning.py`, `webhooks.py`).
- `database/` — SQLite persistence, migrations, append-only ticket audit events (`ticket_audit_events`), dynamic model routing logs (`routing_events`), background bulk job/row tracking (`bulk_jobs`, `bulk_job_rows`), DB-level pagination, and batch transactions (`sqlite_store.py`).
- `evaluation/` — Dev eval set (`dev_dataset.py`), held-out Model Lab set (`lab_dataset.py`), multilingual eval (`multilingual_dataset.py`), metrics, and benchmark CLI.
- `services/` — Shared orchestration layer (`ticket_service.py`).
- `ui/` — Streamlit UI modules and design system (`styles.py`, `components.py`, page modules).
- `scripts/` — Sanitized synthetic sample DB generator (`seed_sample_db.py`).
- `tests/` — Unit and integration tests (fast mocked inference for CI).

## 5. Development Conventions
- **Code Style:** Small, single-purpose functions; early returns; no duplicate inference or DB filter logic; concise docstrings.
- **Validation & Safety:** Validate message length (`5`–`2000` chars), CSV size/rows, API payload size (`32 KB`), metadata limits, and experimental checkpoint resource caps; never leak stack traces or commit local `.db` / `.env` files.
- **Testing:** Run `python -m pytest -q` after edits; clearly separate dev evaluation sets from held-out test metrics and never fabricate results.
