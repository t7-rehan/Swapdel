"""Centralized design system and CSS tokens for Swapdel's light-mode AI SaaS UI."""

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
    --text-muted: #64748B;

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
    --shadow-focus: 0 0 0 3px rgba(37, 99, 235, 0.12);
    --transition: all 0.16s cubic-bezier(0.16, 1, 0.3, 1);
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
}

.st-key-nav_strip div.stButton > button[kind="secondary"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
}

.st-key-nav_strip div.stButton > button[kind="secondary"]:hover {
    background: var(--bg-subtle) !important;
    color: var(--text-primary) !important;
}

.st-key-nav_strip div.stButton > button[kind="primary"] {
    background: var(--ink-cta) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Hero & Page Headers */
.swapdel-hero {
    text-align: center;
    padding: 2rem 1rem 1.75rem 1rem;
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
    transition: var(--transition);
    max-width: 820px;
    margin: 0 auto 1.5rem auto;
}

.st-key-overview_composer:focus-within,
.st-key-ticket_composer:focus-within {
    border-color: var(--accent-border);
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
    transition: var(--transition);
    margin-bottom: 0.9rem;
}

.saas-card:hover {
    border-color: var(--border-strong);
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

@media (max-width: 768px) {
    .metric-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .metric-cell {
        border-bottom: 1px solid var(--border-hairline);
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
    transition: var(--transition);
}

.pipeline-node.is-active {
    border-color: var(--accent-border);
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFF 100%);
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
    color: var(--border-strong);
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

/* Standard Inputs & Controls */
div[data-testid="stTextInput"] input,
div[data-testid="stSelectbox"] > div > div {
    background-color: var(--bg-surface) !important;
    border-color: var(--border-hairline) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

/* Global Buttons */
div.stButton > button {
    border-radius: var(--radius-md);
    font-weight: 500;
    font-size: 0.86rem;
    border: 1px solid var(--border-hairline);
    transition: var(--transition);
}

div.stButton > button[kind="primary"] {
    background-color: var(--ink-cta);
    color: #FFFFFF;
    border-color: var(--ink-cta);
    font-weight: 600;
}

div.stButton > button[kind="primary"]:hover {
    background-color: var(--ink-cta-hover);
    border-color: var(--ink-cta-hover);
}

div.stButton > button[kind="secondary"] {
    background-color: var(--bg-surface);
    color: var(--text-primary);
}

div.stButton > button[kind="secondary"]:hover {
    background-color: var(--bg-hover);
    border-color: var(--border-strong);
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
</style>
"""
