# Swapdel — Project Requirements & Development Conventions

## 1. Product Overview
- **Name:** Swapdel
- **Tagline:** *Every customer message. Routed intelligently.*
- **Purpose:** AI-powered customer support classification and intelligent ticket-routing application demonstrating practical model handling, model selection, orchestration, inference optimization, and monitoring.

## 2. AI Models (Pretrained Hugging Face)
1. **Zero-Shot Classification:** `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33`
   - Categories: `Billing/Payment`, `Delivery/Shipping`, `Technical Issue`, `Refund/Return`, `Account/Login`, `General Inquiry`
2. **Sentiment Analysis:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`
   - Outputs: `POSITIVE` / `NEGATIVE` with confidence score.
- **Constraints:** No training from scratch. Use centralized model registry, lazy loading, model caching, and CPU fallback when GPU memory is unavailable.

## 3. Business Logic
- **Department Mapping:**
  - `Billing/Payment` → `Finance`
  - `Delivery/Shipping` → `Logistics`
  - `Technical Issue` → `Technical Support`
  - `Refund/Return` → `Returns Team`
  - `Account/Login` → `Account Support`
  - `General Inquiry` → `General Support`
- **Priority Rules:** Configurable rules; negative sentiment must **not** automatically mean high priority.
- **Human Review:** Flag uncertain predictions (e.g., low classification confidence or small margin between top-2 categories).

## 4. Tech Stack & Constraints
- **Stack:** Python, Streamlit, Hugging Face `transformers`, PyTorch, SQLite, Pandas, Custom CSS.
- **Target OS:** Windows (local execution), CPU fallback supported.
- **Architecture:** Modular folder structure separating frontend (`app/`), backend (`src/`), database (`data/`), and tests (`tests/`).

## 5. Development Conventions
- **Code Style:** Small, single-purpose functions; early returns; no duplicate logic; concise docstrings.
- **Error Handling & Validation:** Validate all user inputs (empty/whitespace, length bounds) and handle model/DB errors gracefully.
- **Testing:** Unit tests for business rules, model router/registry (mocked inference for fast CI), and database persistence.
- **UI/UX:** Minimalist light-mode AI SaaS aesthetic with generous whitespace, rounded cards, subtle borders, strong typography, and a prominent message input + visualized 6-step processing pipeline.
