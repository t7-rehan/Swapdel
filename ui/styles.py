"""Centralized design system and CSS tokens for Swapdel's light-mode AI SaaS UI."""

import re

SWAPDEL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-canvas: #FAFAFC;
    --bg-surface: #FFFFFF;
    --bg-subtle: #F3F4F6;
    --bg-hover: #F8FAFC;

    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #5B6779;

    --border-hairline: #E2E8F0;
    --border-strong: #CBD5E1;

    --accent: #2563EB;
    --accent-hover: #1D4ED8;
    --accent-soft: #EFF6FF;
    --accent-border: #BFDBFE;
    --ink-cta: #0F172A;
    --ink-cta-hover: #1E293B;

    --success-bg: #ECFDF5;
    --success-fg: #047857;
    --success-border: #A7F3D0;

    --warn-bg: #FFFBEB;
    --warn-fg: #B45309;
    --warn-border: #FDE68A;

    --danger-bg: #FEF2F2;
    --danger-fg: #B91C1C;
    --danger-border: #FECACA;

    --radius-xl: 20px;
    --radius-lg: 14px;
    --radius-md: 10px;
    --radius-pill: 9999px;

    --shadow-composer: 0 8px 30px -6px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
    --shadow-card-hover: 0 2px 8px -2px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-focus: 0 0 0 3px rgba(37, 99, 235, 0.14);
    --ease-out: cubic-bezier(0.2, 0.8, 0.2, 1);
    --dur-fast: 120ms;
    --dur-mid: 150ms;
    --dur-nav: 160ms;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

[data-testid="stSidebar"] {
    display: none;
}

html, body, .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background-color: var(--bg-canvas);
    color: var(--text-primary);
    -webkit-font-smoothing: antialiased;
}

code, pre, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
}

.block-container {
    max-width: 1060px;
    padding-top: 1.25rem;
    padding-bottom: 4.5rem;
}

/* Top Brand Bar */
.swapdel-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding: 0.5rem 0 1rem 0;
    border-bottom: 1px solid var(--border-hairline);
    margin-bottom: 0.9rem;
}

.swapdel-brand {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.65rem;
}

.swapdel-wordmark {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.04em;
    color: var(--text-primary);
    line-height: 1;
}

.swapdel-wordmark-dot {
    color: var(--accent);
}

.swapdel-tagline {
    font-size: 0.84rem;
    color: var(--text-muted);
    font-weight: 400;
}

.swapdel-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.78rem;
    border-radius: var(--radius-pill);
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--text-secondary);
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: var(--radius-pill);
    display: inline-block;
}

.dot-ready { background-color: #10B981; }
.dot-idle { background-color: var(--accent); }

/* Sleek Compact Navigation Strip */
.st-key-nav_strip {
    margin-bottom: 1.25rem;
}

.st-key-nav_strip [data-testid="stHorizontalBlock"] {
    gap: 0.35rem !important;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-pill);
    padding: 0.28rem;
    width: fit-content;
    max-width: 100%;
    flex-wrap: wrap;
}

.st-key-nav_strip [data-testid="stColumn"] {
    width: auto !important;
    flex: 0 0 auto !important;
    min-width: fit-content !important;
}

.st-key-nav_strip div.stButton > button {
    border-radius: var(--radius-pill) !important;
    padding: 0.38rem 0.95rem !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    min-height: 0 !important;
    height: auto !important;
    border: 1px solid transparent !important;
    white-space: nowrap;
    transform: none !important;
    transition:
        background-color var(--dur-nav) var(--ease-out),
        color var(--dur-nav) var(--ease-out),
        border-color var(--dur-nav) var(--ease-out),
        box-shadow var(--dur-fast) var(--ease-out);
}

.st-key-nav_strip div.stButton > button[kind="secondary"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
}

.st-key-nav_strip div.stButton > button[kind="secondary"]:hover {
    background: var(--bg-subtle) !important;
    color: var(--text-primary) !important;
}

.st-key-nav_strip div.stButton > button[kind="secondary"]:active {
    background: var(--border-hairline) !important;
    color: var(--text-primary) !important;
}

.st-key-nav_strip div.stButton > button[kind="primary"] {
    background: var(--ink-cta) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

.st-key-nav_strip div.stButton > button[kind="primary"]:hover {
    background: var(--ink-cta-hover) !important;
}

.st-key-nav_strip div.stButton > button:focus-visible {
    outline: none !important;
    box-shadow: var(--shadow-focus) !important;
    border-color: var(--accent-border) !important;
}

/* Hero & Page Headers */
.swapdel-hero {
    text-align: center;
    padding: 1.55rem 1rem 1.35rem 1rem;
}

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.26rem 0.78rem;
    border-radius: var(--radius-pill);
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-hover);
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    margin-bottom: 1rem;
}

.swapdel-hero h1 {
    font-size: clamp(2rem, 4vw, 2.85rem);
    font-weight: 700;
    letter-spacing: -0.04em;
    line-height: 1.12;
    color: var(--text-primary);
    margin: 0 0 0.8rem 0;
}

.swapdel-hero p {
    font-size: 1.04rem;
    line-height: 1.6;
    color: var(--text-secondary);
    max-width: 590px;
    margin: 0 auto;
}

.page-header {
    margin-bottom: 1.5rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--border-hairline);
}

.page-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent);
    margin-bottom: 0.3rem;
}

.page-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0 0 0.25rem 0;
}

.page-subtitle {
    font-size: 0.94rem;
    color: var(--text-secondary);
    margin: 0;
}

/* Centerpiece AI Composer Shell */
.st-key-overview_composer,
.st-key-ticket_composer {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-xl);
    padding: 1.15rem 1.35rem 1rem 1.35rem;
    box-shadow: var(--shadow-composer);
    transition:
        border-color var(--dur-fast) var(--ease-out),
        box-shadow var(--dur-fast) var(--ease-out);
    max-width: 820px;
    margin: 0 auto 1.5rem auto;
}

.st-key-overview_composer:hover,
.st-key-ticket_composer:hover {
    border-color: var(--border-strong);
}

.st-key-overview_composer:focus-within,
.st-key-ticket_composer:focus-within {
    border-color: var(--accent);
    box-shadow: var(--shadow-composer), var(--shadow-focus);
}

/* Remove inner box border on composer textareas so there is no double-box effect */
.st-key-overview_composer div[data-testid="stTextArea"] > div,
.st-key-ticket_composer div[data-testid="stTextArea"] > div,
.st-key-overview_composer div[data-testid="stTextArea"] textarea,
.st-key-ticket_composer div[data-testid="stTextArea"] textarea {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.25rem 0 !important;
    font-size: 1rem !important;
    line-height: 1.6 !important;
    color: var(--text-primary) !important;
}

.st-key-overview_composer div[data-testid="stTextArea"] textarea::placeholder,
.st-key-ticket_composer div[data-testid="stTextArea"] textarea::placeholder {
    color: #94A3B8 !important;
}

.composer-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-bottom: 0.55rem;
    margin-bottom: 0.35rem;
    border-bottom: 1px solid #F1F5F9;
}

.composer-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-secondary);
}

.composer-divider {
    border-top: 1px solid #F1F5F9;
    margin: 0.45rem 0 0.75rem 0;
}

/* Suggestion Pills */
.st-key-sample_chips div.stButton > button {
    border-radius: var(--radius-pill) !important;
    padding: 0.28rem 0.75rem !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    background: var(--bg-hover) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-hairline) !important;
    min-height: 0 !important;
}

.st-key-sample_chips div.stButton > button:hover {
    background: var(--accent-soft) !important;
    border-color: var(--accent-border) !important;
    color: var(--accent-hover) !important;
}

/* General Cards & Surfaces */
.saas-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.4rem;
    transition: border-color var(--dur-mid) var(--ease-out);
    margin-bottom: 0.9rem;
    overflow-wrap: anywhere;
}

.saas-card code,
.saas-meta code,
.ui-subcard code {
    overflow-wrap: anywhere;
    word-break: break-word;
}

.saas-card > div > div {
    min-width: 0;
}

.saas-card:hover {
    border-color: var(--border-strong);
}

.saas-card--compact {
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.55rem;
}

.saas-card--amber {
    background: var(--warn-bg);
    border-color: var(--warn-border);
}

.saas-card--green {
    background: var(--success-bg);
    border-color: var(--success-border);
}

.saas-divider {
    border: none;
    border-top: 1px solid var(--border-hairline);
    margin: 0.8rem 0;
}

.ui-subcard {
    margin-top: 0.55rem;
    padding: 0.55rem 0.75rem;
    background: var(--bg-hover);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
}

.saas-card.is-interactive,
a .saas-card {
    transition:
        border-color var(--dur-mid) var(--ease-out),
        box-shadow var(--dur-mid) var(--ease-out);
}

.saas-card.is-interactive:hover,
a:hover .saas-card {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-card-hover);
}

.saas-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.saas-value {
    font-size: 1.12rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.35;
}

.saas-meta {
    font-size: 0.84rem;
    color: var(--text-secondary);
    margin-top: 0.3rem;
    line-height: 1.45;
}

/* Restrained Single-Surface Metric Strip */
.metric-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    overflow: hidden;
    margin-bottom: 1.25rem;
}

.metric-cell {
    padding: 1rem 1.2rem;
    border-right: 1px solid var(--border-hairline);
}

.metric-cell:last-child {
    border-right: none;
}

.metric-num {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}

@media (max-width: 960px) {
    .st-key-nav_strip [data-testid="stHorizontalBlock"] {
        border-radius: var(--radius-lg);
        padding: 0.35rem;
        width: 100%;
    }
    .st-key-queue_view_bar [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
        gap: 0.4rem !important;
    }
    .st-key-queue_view_bar [data-testid="stColumn"] {
        flex: 1 1 150px !important;
        min-width: 140px !important;
    }
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 0.85rem;
        padding-bottom: 3rem;
    }
    .metric-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .metric-cell {
        border-bottom: 1px solid var(--border-hairline);
    }
    .metric-cell:nth-child(2n) {
        border-right: none;
    }
    .metric-cell:nth-last-child(-n+2) {
        border-bottom: none;
    }
    .pipeline-node {
        min-width: 122px;
    }
}

@media (max-width: 520px) {
    .st-key-nav_strip div.stButton > button {
        padding: 0.34rem 0.7rem !important;
        font-size: 0.8rem !important;
    }
    .swapdel-hero {
        padding: 1.15rem 0.25rem 1rem 0.25rem;
    }
    .st-key-overview_composer,
    .st-key-ticket_composer {
        padding: 0.95rem 1rem 0.9rem 1rem;
    }
    .metric-strip {
        grid-template-columns: 1fr;
    }
    .metric-cell {
        border-right: none;
    }
    .metric-cell:nth-last-child(-n+2) {
        border-bottom: 1px solid var(--border-hairline);
    }
    .metric-cell:last-child {
        border-bottom: none;
    }
}

/* Intentional Connected 6-Step Pipeline */
.pipeline-track {
    display: flex;
    align-items: stretch;
    gap: 0.4rem;
    overflow-x: auto;
    padding: 0.25rem 0 0.5rem 0;
}

.pipeline-node {
    flex: 1 1 0;
    min-width: 138px;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    padding: 0.9rem 0.85rem;
    transition: border-color var(--dur-mid) var(--ease-out);
}

.pipeline-node.is-active {
    border-color: var(--accent-border);
    border-top: 2px solid var(--accent);
    background: var(--bg-surface);
}

.pipeline-node-idx {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    color: var(--accent);
    margin-bottom: 0.3rem;
}

.pipeline-node-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.25rem;
    line-height: 1.25;
}

.pipeline-node-detail {
    font-size: 0.75rem;
    color: var(--text-secondary);
    line-height: 1.35;
}

.pipeline-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-muted);
    font-size: 0.95rem;
    font-weight: 600;
    flex: 0 0 auto;
    padding: 0 0.05rem;
}

/* Pills & Badges */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.22rem 0.65rem;
    border-radius: var(--radius-pill);
    font-size: 0.75rem;
    font-weight: 600;
    line-height: 1.3;
    white-space: nowrap;
}

.pill-blue { background: var(--accent-soft); color: var(--accent-hover); border: 1px solid var(--accent-border); }
.pill-green { background: var(--success-bg); color: var(--success-fg); border: 1px solid var(--success-border); }
.pill-amber { background: var(--warn-bg); color: var(--warn-fg); border: 1px solid var(--warn-border); }
.pill-red { background: var(--danger-bg); color: var(--danger-fg); border: 1px solid var(--danger-border); }
.pill-critical { background: #7F1D1D; color: #FFFFFF; border: 1px solid #991B1B; }
.pill-gray { background: var(--bg-subtle); color: var(--text-secondary); border: 1px solid var(--border-hairline); }

/* Standard Inputs & Controls (fixed 1px border to prevent layout shifts) */
div[data-testid="stTextInput"] div[data-baseweb="base-input"],
div[data-testid="stTextArea"]:not(.st-key-overview_composer div[data-testid="stTextArea"]):not(.st-key-ticket_composer div[data-testid="stTextArea"]) div[data-baseweb="textarea"],
div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"],
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background-color: var(--bg-surface) !important;
    border-color: var(--border-hairline) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    transition:
        border-color var(--dur-fast) var(--ease-out),
        box-shadow var(--dur-fast) var(--ease-out) !important;
}

div[data-testid="stTextInput"] div[data-baseweb="base-input"]:hover,
div[data-testid="stTextArea"]:not(.st-key-overview_composer div[data-testid="stTextArea"]):not(.st-key-ticket_composer div[data-testid="stTextArea"]) div[data-baseweb="textarea"]:hover,
div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"]:hover,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:hover {
    border-color: var(--border-strong) !important;
}

div[data-testid="stTextInput"] div[data-baseweb="base-input"]:focus-within,
div[data-testid="stTextArea"]:not(.st-key-overview_composer div[data-testid="stTextArea"]):not(.st-key-ticket_composer div[data-testid="stTextArea"]) div[data-baseweb="textarea"]:focus-within,
div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"]:focus-within,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: var(--shadow-focus) !important;
    outline: none !important;
}

/* Global Buttons */
div.stButton > button,
div[data-testid="stDownloadButton"] > button,
div[data-testid="stFormSubmitButton"] > button {
    border-radius: var(--radius-md);
    font-weight: 500;
    font-size: 0.86rem;
    border: 1px solid var(--border-hairline);
    transition:
        background-color var(--dur-mid) var(--ease-out),
        border-color var(--dur-mid) var(--ease-out),
        color var(--dur-mid) var(--ease-out),
        box-shadow var(--dur-fast) var(--ease-out),
        transform 90ms var(--ease-out);
}

div.stButton > button:focus-visible,
div[data-testid="stDownloadButton"] > button:focus-visible,
div[data-testid="stFormSubmitButton"] > button:focus-visible {
    outline: none;
    border-color: var(--accent);
    box-shadow: var(--shadow-focus);
}

div.stButton > button:active:not(:disabled),
div[data-testid="stDownloadButton"] > button:active:not(:disabled),
div[data-testid="stFormSubmitButton"] > button:active:not(:disabled) {
    transform: translateY(1px);
}

div.stButton > button[kind="primary"],
div[data-testid="stDownloadButton"] > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background-color: var(--ink-cta);
    color: #FFFFFF;
    border-color: var(--ink-cta);
    font-weight: 600;
}

div.stButton > button[kind="primary"]:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button[kind="primary"]:hover:not(:disabled),
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover:not(:disabled) {
    background-color: var(--ink-cta-hover);
    border-color: var(--ink-cta-hover);
}

div.stButton > button[kind="primary"]:active:not(:disabled),
div[data-testid="stDownloadButton"] > button[kind="primary"]:active:not(:disabled),
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:active:not(:disabled) {
    background-color: #020617;
    border-color: #020617;
}

div.stButton > button[kind="secondary"],
div[data-testid="stDownloadButton"] > button[kind="secondary"],
div[data-testid="stFormSubmitButton"] > button[kind="secondary"] {
    background-color: var(--bg-surface);
    color: var(--text-primary);
}

div.stButton > button[kind="secondary"]:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button[kind="secondary"]:hover:not(:disabled),
div[data-testid="stFormSubmitButton"] > button[kind="secondary"]:hover:not(:disabled) {
    background-color: var(--bg-hover);
    border-color: var(--border-strong);
}

div.stButton > button[kind="secondary"]:active:not(:disabled),
div[data-testid="stDownloadButton"] > button[kind="secondary"]:active:not(:disabled),
div[data-testid="stFormSubmitButton"] > button[kind="secondary"]:active:not(:disabled) {
    background-color: var(--bg-subtle);
}

/* Expandable Sections (native CSS only, zero JS or rerenders) */
div[data-testid="stExpander"] details {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
    transition:
        border-color var(--dur-mid) var(--ease-out),
        box-shadow var(--dur-mid) var(--ease-out);
}

div[data-testid="stExpander"] details:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-card-hover);
}

div[data-testid="stExpander"] summary {
    border-radius: var(--radius-md);
    transition:
        background-color var(--dur-mid) var(--ease-out),
        box-shadow var(--dur-fast) var(--ease-out);
}

div[data-testid="stExpander"] summary:hover {
    background-color: var(--bg-hover);
}

div[data-testid="stExpander"] summary:focus-visible {
    outline: none;
    box-shadow: var(--shadow-focus);
}

div[data-testid="stExpander"] summary svg {
    transition: transform var(--dur-nav) var(--ease-out);
}

@supports selector(::details-content) and (interpolate-size: allow-keywords) {
    div[data-testid="stExpander"] details {
        interpolate-size: allow-keywords;
    }
    div[data-testid="stExpander"] details::details-content {
        block-size: 0;
        opacity: 0;
        overflow: clip;
        transition:
            block-size var(--dur-nav) var(--ease-out),
            opacity var(--dur-mid) var(--ease-out),
            content-visibility var(--dur-nav) allow-discrete;
    }
    div[data-testid="stExpander"] details[open]::details-content {
        block-size: auto;
        opacity: 1;
        overflow: visible;
    }
}

/* Status Messages & Alerts (non-replaying @starting-style fade) */
div[data-testid="stAlertContainer"] {
    border-radius: var(--radius-md);
    border-width: 1px;
    border-style: solid;
    transition:
        opacity var(--dur-mid) var(--ease-out),
        border-color var(--dur-mid) var(--ease-out),
        background-color var(--dur-mid) var(--ease-out);
}

div[data-testid="stAlertContainer"][role="status"] {
    border-color: var(--border-hairline);
}

div[data-testid="stAlertContainer"][role="alert"] {
    border-color: rgba(180, 83, 9, 0.25);
}

@starting-style {
    div[data-testid="stAlertContainer"] {
        opacity: 0;
    }
}

/* Empty States */
.empty-state {
    background: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius-lg);
    padding: 2.5rem 1.5rem;
    text-align: center;
    color: var(--text-secondary);
}

.empty-state h4 {
    color: var(--text-primary);
    font-weight: 600;
    margin: 0 0 0.4rem 0;
}

.empty-state p {
    margin: 0;
    font-size: 0.9rem;
}

/* Section Heading Rhythm */
.section-kicker {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin: 1.5rem 0 0.7rem 0;
}

/* Overview & Shared Dashboard Refinements */
.ov-section-head,
.ui-section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.45rem 1rem;
    margin: 1.6rem 0 0.7rem 0;
}

.ov-section-title,
.ui-section-title {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
}

.ov-section-note,
.ui-section-note {
    font-size: 0.78rem;
    color: var(--text-muted);
}

.ov-kpi-grid,
.ui-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 0.85rem;
}

.ui-kpi-grid--3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
}

.ui-kpi-grid--2 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
}

.ov-kpi-card,
.ui-kpi-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-top: 2px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    padding: 0.95rem 1.1rem;
    transition: border-color var(--dur-mid) var(--ease-out);
}

.ov-kpi-card:hover,
.ui-kpi-card:hover {
    border-color: var(--border-strong);
}

.ov-kpi-card.is-accent,
.ui-kpi-card.is-accent { border-top-color: var(--accent); }
.ov-kpi-card.is-warn,
.ui-kpi-card.is-warn { border-top-color: var(--warn-fg); }
.ov-kpi-card.is-danger,
.ui-kpi-card.is-danger { border-top-color: var(--danger-fg); }
.ov-kpi-card.is-ok,
.ui-kpi-card.is-ok { border-top-color: var(--success-fg); }

.ov-kpi-head,
.ui-kpi-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    margin-bottom: 0.45rem;
}

.ov-kpi-label,
.ui-kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
}

.ov-kpi-value,
.ui-kpi-value {
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.1;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    margin-bottom: 0.35rem;
}

.ov-kpi-meta,
.ui-kpi-meta {
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.4;
}

.ov-substrip,
.ui-substrip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    overflow: hidden;
    margin-bottom: 0.85rem;
}

.ov-subcell,
.ui-subcell {
    padding: 0.8rem 1.1rem;
    border-right: 1px solid var(--border-hairline);
}

.ov-subcell:last-child,
.ui-subcell:last-child {
    border-right: none;
}

.ov-subvalue,
.ui-subvalue {
    font-size: 1.12rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}

.ov-panel-head,
.ui-panel-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}

.ov-panel-title,
.ui-panel-title {
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.3;
}

.ov-panel-sub,
.ui-panel-sub {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.15rem;
    line-height: 1.4;
}

.ov-panel-empty,
.ui-panel-empty {
    background: var(--bg-hover);
    border: 1px dashed var(--border-hairline);
    border-radius: var(--radius-md);
    padding: 1.6rem 1rem;
    text-align: center;
    font-size: 0.84rem;
    color: var(--text-secondary);
}

.ov-footnote,
.ui-footnote {
    font-size: 0.77rem;
    color: var(--text-muted);
    margin-top: 0.55rem;
    line-height: 1.45;
}

/* Harmonized Tabs (used in Model Monitor) */
div[data-testid="stTabs"] button[data-testid="stTab"] {
    font-size: 0.86rem;
    font-weight: 500;
    color: var(--text-secondary);
    transition: color var(--dur-fast) var(--ease-out);
}

div[data-testid="stTabs"] button[data-testid="stTab"][aria-selected="true"] {
    font-weight: 600;
    color: var(--text-primary);
}

@media (max-width: 900px) {
    .ov-kpi-grid,
    .ui-kpi-grid,
    .ui-kpi-grid--3,
    .ov-substrip,
    .ui-substrip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .ov-subcell,
    .ui-subcell {
        border-bottom: 1px solid var(--border-hairline);
    }
    .ov-subcell:nth-child(2n),
    .ui-subcell:nth-child(2n) {
        border-right: none;
    }
    .ov-subcell:nth-last-child(-n+2),
    .ui-subcell:nth-last-child(-n+2) {
        border-bottom: none;
    }
}

@media (max-width: 520px) {
    .ov-kpi-grid,
    .ui-kpi-grid,
    .ui-kpi-grid--3,
    .ui-kpi-grid--2,
    .ov-substrip,
    .ui-substrip {
        grid-template-columns: 1fr;
    }
    .ov-subcell,
    .ui-subcell {
        border-right: none;
    }
    .ov-subcell:nth-last-child(-n+2),
    .ui-subcell:nth-last-child(-n+2) {
        border-bottom: 1px solid var(--border-hairline);
    }
    .ov-subcell:last-child,
    .ui-subcell:last-child {
        border-bottom: none;
    }
}

@media (prefers-reduced-motion: reduce) {
    .st-key-nav_strip div.stButton > button,
    div.stButton > button,
    div[data-testid="stDownloadButton"] > button,
    div[data-testid="stFormSubmitButton"] > button,
    .saas-card,
    .ov-kpi-card,
    .ui-kpi-card,
    .pipeline-node,
    .st-key-overview_composer,
    .st-key-ticket_composer,
    div[data-testid="stExpander"] details,
    div[data-testid="stExpander"] details::details-content,
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] svg,
    div[data-testid="stAlertContainer"],
    div[data-testid="stTextInput"] div[data-baseweb="base-input"],
    div[data-testid="stTextArea"] div[data-baseweb="textarea"],
    div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
        transition: none !important;
        animation: none !important;
    }
    div.stButton > button:active:not(:disabled),
    div[data-testid="stDownloadButton"] > button:active:not(:disabled),
    div[data-testid="stFormSubmitButton"] > button:active:not(:disabled) {
        transform: none !important;
    }
}
</style>
"""


def _compact_css(raw_style_block: str) -> str:
    """Strip CSS comments and excess formatting whitespace once at import time."""
    no_comments = re.sub(r"/\*.*?\*/", "", raw_style_block, flags=re.S)
    collapsed = re.sub(r"\s+", " ", no_comments).strip()
    collapsed = re.sub(r"\s*([{};])\s*", r"\1", collapsed)
    collapsed = re.sub(r"(?<=[{;])([a-zA-Z-]+)\s*:\s+", r"\1:", collapsed)
    return re.sub(r",\s+", ",", collapsed)


COMPACT_SWAPDEL_CSS = _compact_css(SWAPDEL_CSS)
