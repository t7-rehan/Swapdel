"""Minimalist light-mode AI SaaS CSS for Swapdel."""

SWAPDEL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #FBFBFD;
    --bg-surface: #FFFFFF;
    --bg-subtle: #F4F5F7;
    --text-primary: #111827;
    --text-secondary: #6B7280;
    --border-subtle: #E5E7EB;
    --border-hover: #D1D5DB;
    --accent-primary: #111827;
    --accent-blue: #2563EB;
    --accent-blue-soft: #EFF6FF;
}

/* Hide default Streamlit chrome for a standalone SaaS feel */
#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

[data-testid="stSidebar"] {
    display: none;
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background-color: var(--bg-canvas);
    color: var(--text-primary);
}

.block-container {
    max-width: 1080px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

/* Top Brand Bar */
.swapdel-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding: 0.65rem 0 1.25rem 0;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1.25rem;
}

.swapdel-brand {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
}

.swapdel-wordmark {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
}

.swapdel-tagline {
    font-size: 0.85rem;
    color: var(--text-secondary);
}

.swapdel-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.75rem;
    border-radius: 9999px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-secondary);
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    display: inline-block;
}

.dot-ready { background-color: #10B981; }
.dot-idle { background-color: #2563EB; }

/* Hero Section */
.swapdel-hero {
    text-align: center;
    padding: 2.25rem 1rem 1.75rem 1rem;
}

.swapdel-hero h1 {
    font-size: 2.65rem;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.15;
    color: var(--text-primary);
    margin: 0 0 0.75rem 0;
}

.swapdel-hero p {
    font-size: 1.08rem;
    line-height: 1.6;
    color: var(--text-secondary);
    max-width: 620px;
    margin: 0 auto;
}

/* Surfaces & Cards */
.saas-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.35rem 1.5rem;
    transition: border-color 0.18s ease, transform 0.18s ease;
    margin-bottom: 1rem;
}

.saas-card:hover {
    border-color: var(--border-hover);
}

.saas-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 0.35rem;
}

.saas-value {
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--text-primary);
}

.saas-meta {
    font-size: 0.84rem;
    color: var(--text-secondary);
    margin-top: 0.25rem;
}

/* Pipeline Stage Cards */
.pipeline-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.95rem 0.85rem;
    text-align: center;
    min-height: 112px;
    transition: border-color 0.18s ease, background-color 0.18s ease;
}

.pipeline-card-active {
    border-color: #93C5FD;
    background: #F8FAFF;
}

.pipeline-step-num {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--accent-blue);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.3rem;
}

.pipeline-step-name {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.25rem;
}

.pipeline-step-sub {
    font-size: 0.76rem;
    color: var(--text-secondary);
    line-height: 1.35;
}

/* Pills & Badges */
.pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 9999px;
    font-size: 0.76rem;
    font-weight: 600;
    line-height: 1.3;
}

.pill-blue { background: #EFF6FF; color: #1D4ED8; border: 1px solid #DBEAFE; }
.pill-green { background: #ECFDF5; color: #047857; border: 1px solid #D1FAE5; }
.pill-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FEF3C7; }
.pill-red { background: #FEF2F2; color: #B91C1C; border: 1px solid #FEE2E2; }
.pill-gray { background: #F3F4F6; color: #374151; border: 1px solid #E5E7EB; }

/* Input Box Polish */
div[data-testid="stTextArea"] textarea {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
    font-size: 0.98rem !important;
    color: var(--text-primary) !important;
    transition: border-color 0.15s ease;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
}

/* Buttons */
div.stButton > button {
    border-radius: 10px;
    font-weight: 500;
    font-size: 0.88rem;
    border: 1px solid var(--border-subtle);
    transition: all 0.16s ease;
}

div.stButton > button[kind="primary"] {
    background-color: var(--accent-primary);
    color: #FFFFFF;
    border-color: var(--accent-primary);
    font-weight: 600;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #1F2937;
    border-color: #1F2937;
}

div.stButton > button[kind="secondary"]:hover {
    border-color: var(--border-hover);
    background-color: var(--bg-subtle);
}

/* Empty States */
.empty-state {
    background: var(--bg-surface);
    border: 1px dashed var(--border-hover);
    border-radius: 16px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    color: var(--text-secondary);
}

.empty-state h4 {
    color: var(--text-primary);
    margin-bottom: 0.4rem;
}
</style>
"""
