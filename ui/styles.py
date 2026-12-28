"""Centralized design system and CSS tokens for Swapdel's light-mode AI SaaS UI."""

SWAPDEL_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap">
<style>

:root {
    --bg-canvas: #F8FAFC;
    --bg-surface: #FFFFFF;
    --bg-subtle: #F1F5F9;
    --bg-hover: #F8FAFC;

    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;

    --border-hairline: #E2E8F0;
    --border-subtle: #F1F5F9;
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

    --text-xs: 0.75rem;
    --text-sm: 0.84rem;
    --text-base: 0.9375rem;
    --text-md: 1.02rem;
    --text-lg: 1.25rem;
    --text-xl: 1.65rem;

    --radius-xl: 18px;
    --radius-lg: 14px;
    --radius-md: 10px;
    --radius-sm: 8px;
    --radius-pill: 9999px;

    --shadow-card: 0 1px 2px rgba(15, 23, 42, 0.03);
    --shadow-card-hover: 0 10px 26px -6px rgba(15, 23, 42, 0.08), 0 2px 6px rgba(15, 23, 42, 0.04);
    --shadow-composer: 0 10px 30px -8px rgba(15, 23, 42, 0.07), 0 1px 3px rgba(15, 23, 42, 0.04);
    --shadow-focus: 0 0 0 3px rgba(37, 99, 235, 0.12);
    --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
    --ease-press: cubic-bezier(0.2, 0.8, 0.2, 1);
    --dur-press: 120ms;
    --dur-hover: 180ms;
    --dur-modal: 240ms;
    --dur-enter: 280ms;
    --transition: border-color var(--dur-hover) var(--ease-out), box-shadow var(--dur-hover) var(--ease-out), background-color var(--dur-hover) var(--ease-out);
}

/* ============================================================
   60 FPS GPU-Composited Keyframes (transform + opacity only)
   ============================================================ */
@keyframes swapdelFadeSlideUp {
    from {
        opacity: 0;
        transform: translate3d(0, 8px, 0);
    }
    to {
        opacity: 1;
        transform: translate3d(0, 0, 0);
    }
}

@keyframes swapdelFadeSlideIn {
    from {
        opacity: 0;
        transform: translate3d(0, 5px, 0);
    }
    to {
        opacity: 1;
        transform: translate3d(0, 0, 0);
    }
}

@keyframes swapdelNavIndicatorIn {
    from {
        opacity: 0;
        transform: translate3d(0, -50%, 0) scaleY(0.3);
    }
    to {
        opacity: 1;
        transform: translate3d(0, -50%, 0) scaleY(1);
    }
}

@keyframes swapdelPopoverIn {
    from {
        opacity: 0;
        transform: translate3d(0, -4px, 0) scale(0.985);
    }
    to {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
    }
}

@keyframes swapdelAlertIn {
    from {
        opacity: 0;
        transform: translate3d(0, -5px, 0) scale(0.99);
    }
    to {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
    }
}

@keyframes swapdelModalBackdropIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes swapdelModalIn {
    from {
        opacity: 0;
        transform: translate3d(0, 10px, 0) scale(0.975);
    }
    to {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
    }
}

@keyframes swapdelProgressBarIn {
    from {
        opacity: 0.7;
        transform: scaleX(0.94);
    }
    to {
        opacity: 1;
        transform: scaleX(1);
    }
}

@keyframes swapdelChartReveal {
    from {
        opacity: 0;
        transform: translate3d(0, 6px, 0);
    }
    to {
        opacity: 1;
        transform: translate3d(0, 0, 0);
    }
}

/* Smooth Page Stage Entrance (triggers on route switches without blocking clicks) */
[class*="st-key-page_stage_"] {
    animation: swapdelFadeSlideUp var(--dur-enter) var(--ease-out) both;
}

/* Hide default Streamlit deploy/menu chrome while preserving sidebar toggle control */
#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
    height: 2.75rem !important;
    pointer-events: none;
}

header[data-testid="stHeader"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
    pointer-events: auto;
    color: var(--text-secondary) !important;
    border-radius: var(--radius-md) !important;
}

html, body, .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary);
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
}

.stApp p,
.stApp li,
.stApp input,
.stApp textarea,
.stApp select,
.stApp button,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

.stApp code,
.stApp pre,
.mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
}

.stApp code {
    background: var(--bg-subtle);
    color: var(--text-primary);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 0.1em 0.38em;
    font-size: 0.82em;
    font-weight: 500;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1120px !important;
    padding: 0.75rem 2.25rem 4rem 2.25rem !important;
}

/* ============================================================
   Left SaaS Sidebar Shell (Light Mode)
   ============================================================ */
section[data-testid="stSidebar"] {
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border-hairline) !important;
    min-width: 256px !important;
    max-width: 272px !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 1.1rem 0.9rem 1.4rem 0.9rem;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 0.15rem;
}

.sidebar-brand-block {
    padding: 0.15rem 0.35rem 0.85rem 0.35rem;
}

.swapdel-wordmark {
    font-size: 1.38rem;
    font-weight: 700;
    letter-spacing: -0.04em;
    color: var(--text-primary);
    line-height: 1.05;
    display: block;
}

.swapdel-wordmark-dot {
    color: var(--accent);
}

.swapdel-tagline {
    font-size: 0.76rem;
    color: var(--text-muted);
    font-weight: 400;
    display: block;
    margin-top: 0.25rem;
    line-height: 1.35;
}

/* Workspace / Model Runtime Selector Box */
.sidebar-workspace-card {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.58rem 0.72rem;
    border-radius: var(--radius-md);
    background: var(--bg-hover);
    border: 1px solid var(--border-hairline);
    margin: 0.15rem 0 1.05rem 0;
    transition: border-color var(--dur-hover) var(--ease-out), background-color var(--dur-hover) var(--ease-out);
}

.sidebar-workspace-card:hover {
    border-color: var(--border-strong);
    background: var(--bg-subtle);
}

.sidebar-ws-badge {
    width: 28px;
    height: 28px;
    border-radius: var(--radius-sm);
    background: var(--ink-cta);
    color: #FFFFFF;
    font-size: 0.8rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
    letter-spacing: -0.02em;
}

.sidebar-ws-info {
    min-width: 0;
    flex: 1 1 auto;
}

.sidebar-ws-name {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.2;
}

.sidebar-ws-status {
    display: inline-flex;
    align-items: center;
    gap: 0.36rem;
    font-size: 0.73rem;
    color: var(--text-secondary);
    margin-top: 0.12rem;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: var(--radius-pill);
    display: inline-block;
    flex: 0 0 auto;
}

.dot-ready { background-color: #10B981; }
.dot-idle { background-color: var(--accent); }

.sidebar-section-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    padding: 0.75rem 0.65rem 0.25rem 0.65rem;
    margin: 0;
}

.st-key-sidebar_nav [data-testid="stVerticalBlock"] {
    gap: 0.2rem !important;
}

.st-key-sidebar_nav div.stButton {
    width: 100% !important;
}

.st-key-sidebar_nav div.stButton > button {
    width: 100% !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: var(--radius-md) !important;
    padding: 0.52rem 0.8rem !important;
    font-size: 0.86rem !important;
    min-height: 2.3rem !important;
    position: relative;
    box-shadow: none !important;
    transition:
        transform var(--dur-press) var(--ease-out),
        background-color var(--dur-hover) var(--ease-out),
        border-color var(--dur-hover) var(--ease-out),
        color var(--dur-hover) var(--ease-out),
        box-shadow var(--dur-hover) var(--ease-out) !important;
}

.st-key-sidebar_nav div.stButton > button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}

.st-key-sidebar_nav div.stButton > button[kind="secondary"]:hover {
    background: var(--bg-subtle) !important;
    color: var(--text-primary) !important;
    transform: translate3d(3px, 0, 0) !important;
}

.st-key-sidebar_nav div.stButton > button[kind="secondary"]:active {
    transform: translate3d(2px, 0, 0) scale(0.985) !important;
}

.st-key-sidebar_nav div.stButton > button[kind="primary"] {
    background: var(--accent-soft) !important;
    border: 1px solid var(--accent-border) !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(37, 99, 235, 0.08) !important;
}

.st-key-sidebar_nav div.stButton > button[kind="primary"]:hover {
    transform: none !important;
}

.st-key-sidebar_nav div.stButton > button[kind="primary"]:active {
    transform: scale(0.985) !important;
}

.st-key-sidebar_nav div.stButton > button[kind="primary"]::after {
    content: "";
    position: absolute;
    right: 6px;
    top: 50%;
    height: 56%;
    width: 3px;
    border-radius: var(--radius-pill);
    background: var(--accent);
    transform: translate3d(0, -50%, 0);
    transform-origin: center center;
    animation: swapdelNavIndicatorIn var(--dur-enter) var(--ease-out) both;
}

.sidebar-footer-note {
    margin-top: 1.25rem;
    padding: 0.7rem 0.75rem;
    border-top: 1px solid var(--border-subtle);
    font-size: 0.74rem;
    color: var(--text-muted);
    line-height: 1.45;
}

/* Slim Canvas Workspace Topbar */
.swapdel-canvas-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    padding: 0.2rem 0 0.75rem 0;
    margin-bottom: 1.1rem;
    border-bottom: 1px solid var(--border-hairline);
}

.swapdel-breadcrumb {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: var(--text-sm);
    color: var(--text-muted);
}

.swapdel-breadcrumb-current {
    color: var(--text-primary);
    font-weight: 600;
}

.swapdel-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.75rem;
    border-radius: var(--radius-pill);
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    font-size: var(--text-xs);
    font-weight: 500;
    color: var(--text-secondary);
}

/* ============================================================
   Hero & Page Headers
   ============================================================ */
.swapdel-hero {
    text-align: center;
    padding: 1.6rem 1rem 1.5rem 1rem;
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
    font-size: var(--text-xs);
    font-weight: 600;
    letter-spacing: 0.01em;
    margin-bottom: 0.9rem;
}

.swapdel-hero h1 {
    font-size: clamp(2rem, 3.6vw, 2.65rem);
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.12;
    color: var(--text-primary);
    margin: 0 0 0.75rem 0;
}

.swapdel-hero p {
    font-size: 1rem;
    line-height: 1.6;
    color: var(--text-secondary);
    max-width: 580px;
    margin: 0 auto;
}

.page-header {
    margin-bottom: 1.35rem;
    padding-bottom: 0.95rem;
    border-bottom: 1px solid var(--border-hairline);
}

.page-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent);
    margin-bottom: 0.28rem;
}

.page-title {
    font-size: var(--text-xl);
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0 0 0.25rem 0;
    line-height: 1.2;
}

.page-subtitle {
    font-size: 0.92rem;
    color: var(--text-secondary);
    margin: 0;
    line-height: 1.5;
}

/* ============================================================
   Centerpiece AI Composer Shell
   ============================================================ */
.st-key-overview_composer,
.st-key-ticket_composer {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-xl);
    padding: 1.2rem 1.4rem 1.05rem 1.4rem;
    box-shadow: var(--shadow-composer);
    transition: var(--transition);
    max-width: 840px;
    margin: 0 auto 1.65rem auto;
}

.st-key-overview_composer:focus-within,
.st-key-ticket_composer:focus-within {
    border-color: var(--accent-border);
    box-shadow: var(--shadow-composer), var(--shadow-focus);
}

.st-key-overview_composer div[data-testid="stTextArea"] > div,
.st-key-ticket_composer div[data-testid="stTextArea"] > div,
.st-key-overview_composer div[data-testid="stTextArea"] textarea,
.st-key-ticket_composer div[data-testid="stTextArea"] textarea {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.25rem 0 !important;
    font-size: 0.98rem !important;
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
    border-bottom: 1px solid var(--border-subtle);
}

.composer-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-secondary);
}

.composer-divider {
    border-top: 1px solid var(--border-subtle);
    margin: 0.55rem 0 0.8rem 0;
}

/* Suggestion Pills */
.st-key-sample_chips div.stButton > button {
    border-radius: var(--radius-pill) !important;
    padding: 0.3rem 0.72rem !important;
    font-size: 0.77rem !important;
    font-weight: 500 !important;
    background: var(--bg-hover) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-hairline) !important;
    min-height: 2rem !important;
}

.st-key-sample_chips div.stButton > button:hover {
    background: var(--accent-soft) !important;
    border-color: var(--accent-border) !important;
    color: var(--accent-hover) !important;
}

/* Queue Segmented View Strip */
.st-key-queue_view_strip [data-testid="stHorizontalBlock"] {
    gap: 0.4rem !important;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    padding: 0.32rem;
    box-shadow: var(--shadow-card);
}

.st-key-queue_view_strip div.stButton > button {
    border-radius: var(--radius-md) !important;
    min-height: 2.15rem !important;
    padding: 0.35rem 0.7rem !important;
    font-size: 0.82rem !important;
    white-space: nowrap;
}

.st-key-queue_view_strip div.stButton > button[kind="secondary"] {
    border-color: transparent !important;
    background: transparent !important;
    color: var(--text-secondary) !important;
}

.st-key-queue_view_strip div.stButton > button[kind="secondary"]:hover {
    background: var(--bg-subtle) !important;
    color: var(--text-primary) !important;
}

/* ============================================================
   Unified Cards, Surfaces & Shared Utility Primitives
   ============================================================ */
.saas-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    padding: 1.2rem 1.35rem;
    box-shadow: var(--shadow-card);
    transition:
        transform var(--dur-hover) var(--ease-out),
        border-color var(--dur-hover) var(--ease-out),
        box-shadow var(--dur-hover) var(--ease-out);
    margin-bottom: 0.9rem;
}

.saas-card:hover {
    transform: translate3d(0, -2px, 0);
    border-color: var(--border-strong);
    box-shadow: var(--shadow-card-hover);
}

.saas-card-sm {
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.65rem;
}

.saas-card-warn {
    border-color: var(--warn-border);
    background: var(--warn-bg);
}

.saas-card-success {
    border-color: var(--success-border);
    background: var(--success-bg);
}

.saas-callout {
    margin-top: 0.55rem;
    padding: 0.6rem 0.8rem;
    background: var(--bg-hover);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-md);
}

/* Unify Streamlit native st.container(border=True) with .saas-card */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: var(--radius-lg) !important;
    box-shadow: var(--shadow-card);
    padding: 1.15rem 1.3rem !important;
    transition:
        transform var(--dur-hover) var(--ease-out),
        border-color var(--dur-hover) var(--ease-out),
        box-shadow var(--dur-hover) var(--ease-out);
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translate3d(0, -2px, 0);
    border-color: var(--border-strong) !important;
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
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.35;
}

.saas-title {
    font-weight: 600;
    font-size: var(--text-md);
    color: var(--text-primary);
    line-height: 1.35;
}

.saas-meta {
    font-size: var(--text-sm);
    color: var(--text-secondary);
    margin-top: 0.3rem;
    line-height: 1.48;
}

.saas-copy {
    margin: 0.68rem 0;
    font-size: var(--text-base);
    line-height: 1.58;
    color: var(--text-primary);
}

.saas-excerpt {
    margin: 0.5rem 0 0 0;
    font-size: var(--text-sm);
    color: var(--text-secondary);
    line-height: 1.55;
}

.saas-err-text {
    color: var(--danger-fg);
    margin-top: 0.35rem;
}

.saas-warn-text {
    color: var(--warn-fg);
    margin-top: 0.35rem;
}

.saas-flex-between {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.55rem;
}

.saas-flex-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 0.75rem;
}

.saas-badge-row {
    display: flex;
    gap: 0.35rem;
    flex-wrap: wrap;
    align-items: center;
}

.saas-hr {
    border: none;
    border-top: 1px solid var(--border-subtle);
    margin: 0.85rem 0;
}

.saas-card-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-top: 0.65rem;
    margin-top: 0.65rem;
    border-top: 1px solid var(--border-subtle);
}

.saas-link {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--accent) !important;
    text-decoration: none !important;
}

.saas-link:hover {
    color: var(--accent-hover) !important;
    text-decoration: underline !important;
}

.saas-span-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.65rem;
    padding: 0.48rem 0.72rem;
    margin-top: 0.38rem;
    background: var(--bg-hover);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-sm);
    transition:
        background-color var(--dur-hover) var(--ease-out),
        border-color var(--dur-hover) var(--ease-out),
        transform var(--dur-hover) var(--ease-out);
}

.saas-span-row:hover {
    background: var(--accent-soft);
    border-color: var(--accent-border);
    transform: translate3d(2px, 0, 0);
}

.saas-check-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
    padding: 0.45rem 0.35rem;
    border-radius: var(--radius-sm);
    border-bottom: 1px solid var(--border-subtle);
    transition: background-color 150ms var(--ease-out);
}

.saas-check-row:hover {
    background: var(--bg-hover);
}

.saas-check-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.registry-desc {
    color: var(--text-secondary);
    font-size: 0.88rem;
    line-height: 1.55;
    margin: 0.65rem 0 0 0;
    min-height: 3.4rem;
}

/* Restrained Single-Surface Metric Strip */
.metric-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-card);
    overflow: hidden;
    margin-bottom: 1.25rem;
    transition: border-color var(--dur-hover) var(--ease-out), box-shadow var(--dur-hover) var(--ease-out);
}

.metric-strip:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-card-hover);
}

.metric-cell {
    padding: 1rem 1.2rem;
    border-right: 1px solid var(--border-hairline);
    transition: background-color var(--dur-hover) var(--ease-out);
}

.metric-cell:hover {
    background-color: var(--bg-hover);
}

.metric-cell:last-child {
    border-right: none;
}

.metric-num {
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}

/* Intentional Connected 6-Step Pipeline */
.pipeline-track {
    display: flex;
    align-items: stretch;
    gap: 0.4rem;
    overflow-x: auto;
    padding: 0.2rem 0 0.5rem 0;
}

.pipeline-node {
    flex: 1 1 0;
    min-width: 136px;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-lg);
    padding: 0.9rem 0.85rem;
    box-shadow: var(--shadow-card);
    transition:
        transform var(--dur-hover) var(--ease-out),
        border-color var(--dur-hover) var(--ease-out),
        box-shadow var(--dur-hover) var(--ease-out);
}

.pipeline-node:hover {
    transform: translate3d(0, -2px, 0);
    border-color: var(--accent-border);
    box-shadow: var(--shadow-card-hover);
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
    padding: 0.2rem 0.62rem;
    border-radius: var(--radius-pill);
    font-size: var(--text-xs);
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

/* ============================================================
   Form Controls, Inputs, Dropdowns, Tables, Tabs & Expanders
   ============================================================ */
div[data-testid="stWidgetLabel"] label p,
div[data-testid="stWidgetLabel"] p {
    font-size: 0.8125rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
}

div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background-color: var(--bg-surface) !important;
    border-color: var(--border-hairline) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-size: 0.9rem !important;
    transition: var(--transition);
}

div[data-testid="stTextInput"] input:hover,
div[data-testid="stNumberInput"] input:hover,
div[data-testid="stTextArea"] textarea:hover,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:hover {
    border-color: var(--border-strong) !important;
}

div[data-testid="stTextInput"] input:focus,
div[data-testid="stNumberInput"] input:focus,
div[data-testid="stTextArea"] textarea:focus,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: var(--shadow-focus) !important;
}

/* Dropdown Popovers & List Options */
div[data-baseweb="select"] svg {
    transition: transform var(--dur-hover) var(--ease-out);
}

div[data-baseweb="select"] [aria-expanded="true"] svg {
    transform: rotate(180deg);
}

div[data-baseweb="popover"] {
    animation: swapdelPopoverIn var(--dur-hover) var(--ease-out) both;
    transform-origin: top center;
}

div[data-baseweb="popover"] > div {
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border-hairline) !important;
    box-shadow: 0 12px 28px -6px rgba(15, 23, 42, 0.12), 0 2px 6px rgba(15, 23, 42, 0.05) !important;
}

div[data-baseweb="menu"] li[role="option"] {
    border-radius: 6px;
    transition:
        background-color 140ms var(--ease-out),
        color 140ms var(--ease-out);
}

div[data-baseweb="menu"] li[role="option"]:hover {
    background-color: var(--accent-soft) !important;
    color: var(--text-primary) !important;
}

/* DataFrames & Tables */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border-hairline) !important;
    border-radius: var(--radius-lg) !important;
    overflow: hidden !important;
    background: var(--bg-surface) !important;
    box-shadow: var(--shadow-card);
    transition:
        border-color var(--dur-hover) var(--ease-out),
        box-shadow var(--dur-hover) var(--ease-out);
}

[data-testid="stDataFrame"]:hover {
    border-color: var(--border-strong) !important;
    box-shadow: var(--shadow-card-hover);
}

[data-testid="stTable"] tbody tr {
    transition: background-color 150ms var(--ease-out);
}

[data-testid="stTable"] tbody tr:hover {
    background-color: var(--accent-soft) !important;
}

/* Expanders / Accordions */
[data-testid="stExpander"] details {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: var(--radius-lg) !important;
    box-shadow: var(--shadow-card);
    overflow: hidden;
    transition:
        border-color var(--dur-hover) var(--ease-out),
        box-shadow var(--dur-hover) var(--ease-out);
}

[data-testid="stExpander"] details:hover {
    border-color: var(--border-strong) !important;
}

[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    color: var(--text-primary) !important;
    padding: 0.72rem 1rem !important;
    transition: background-color var(--dur-hover) var(--ease-out);
}

[data-testid="stExpander"] summary:hover {
    background-color: var(--bg-hover) !important;
}

[data-testid="stExpander"] summary svg {
    transition: transform 220ms var(--ease-out);
}

[data-testid="stExpander"] details[open] > div:not(summary) {
    animation: swapdelFadeSlideUp 220ms var(--ease-out) both;
}

@supports (interpolate-size: allow-keywords) {
    :root {
        interpolate-size: allow-keywords;
    }
    [data-testid="stExpander"] details::details-content {
        transition:
            height 240ms var(--ease-out),
            opacity 220ms var(--ease-out),
            content-visibility 240ms allow-discrete;
        height: 0;
        opacity: 0;
        overflow: clip;
    }
    [data-testid="stExpander"] details[open]::details-content {
        height: auto;
        opacity: 1;
    }
}

/* Tabs */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.4rem;
    border-bottom: 1px solid var(--border-hairline);
}

[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    padding: 0.55rem 0.9rem !important;
    border-radius: var(--radius-md) var(--radius-md) 0 0 !important;
    transition:
        color var(--dur-hover) var(--ease-out),
        background-color var(--dur-hover) var(--ease-out);
}

[data-testid="stTabs"] button[role="tab"]:hover {
    background-color: var(--bg-subtle) !important;
    color: var(--text-primary) !important;
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    font-weight: 600 !important;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
    height: 2px !important;
    transition: transform 240ms var(--ease-out), width 240ms var(--ease-out) !important;
}

[data-testid="stTabs"] [role="tabpanel"] {
    animation: swapdelFadeSlideIn 240ms var(--ease-out) both;
}

/* File Uploader */
[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-hover) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: var(--radius-lg) !important;
    transition:
        border-color var(--dur-hover) var(--ease-out),
        background-color var(--dur-hover) var(--ease-out),
        transform var(--dur-hover) var(--ease-out);
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent) !important;
    background: var(--accent-soft) !important;
}

/* Progress Indicators & Status */
[data-testid="stProgressBar"] > div > div {
    background-color: var(--bg-subtle) !important;
    border-radius: var(--radius-pill) !important;
    overflow: hidden;
}

[data-testid="stProgressBar"] > div > div > div > div {
    background-color: var(--accent) !important;
    border-radius: var(--radius-pill) !important;
    transform-origin: left center;
    transition: width 320ms var(--ease-out), background-color var(--dur-hover) var(--ease-out);
    animation: swapdelProgressBarIn 280ms var(--ease-out) both;
}

[data-testid="stStatus"] {
    border-radius: var(--radius-lg) !important;
    border: 1px solid var(--border-hairline) !important;
    animation: swapdelFadeSlideUp var(--dur-enter) var(--ease-out) both;
    transition: border-color var(--dur-hover) var(--ease-out), box-shadow var(--dur-hover) var(--ease-out);
}

/* Notifications (Success, Info, Warning, Error, Toast) */
[data-testid="stAlert"],
[data-testid="stNotification"],
[data-testid="stToast"] {
    border-radius: var(--radius-md) !important;
    animation: swapdelAlertIn 240ms var(--ease-out) both;
    transition: transform var(--dur-hover) var(--ease-out), box-shadow var(--dur-hover) var(--ease-out);
}

[data-testid="stAlert"]:hover,
[data-testid="stToast"]:hover {
    box-shadow: var(--shadow-card-hover);
}

/* Modals & Dialogs (Streamlit Dialog, BaseWeb Modal & Fullscreen Frame) */
div[data-testid="stModal"],
div[data-baseweb="modal"] {
    animation: swapdelModalBackdropIn 220ms var(--ease-out) both;
    transition: opacity var(--dur-modal) var(--ease-out);
}

div[data-testid="stDialog"] div[role="dialog"],
div[data-baseweb="modal"] div[role="dialog"],
[data-testid="stFullScreenFrame"] {
    border-radius: var(--radius-xl) !important;
    border: 1px solid var(--border-hairline) !important;
    box-shadow: 0 24px 48px -12px rgba(15, 23, 42, 0.18) !important;
    animation: swapdelModalIn var(--dur-modal) var(--ease-out) both;
    transition:
        transform var(--dur-modal) var(--ease-out),
        opacity var(--dur-modal) var(--ease-out);
}

div[data-baseweb="modal"][aria-hidden="true"] div[role="dialog"],
div[data-baseweb="modal"] div[role="dialog"][data-closing="true"] {
    opacity: 0;
    transform: translate3d(0, 8px, 0) scale(0.975);
    pointer-events: none;
}

/* Smooth Chart Reveal & Hover Feedback */
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stPlotlyChart"] {
    border-radius: var(--radius-md);
    animation: swapdelChartReveal 320ms var(--ease-out) both;
    transition: opacity var(--dur-hover) var(--ease-out);
}

[data-testid="stVegaLiteChart"] svg path,
[data-testid="stVegaLiteChart"] svg rect {
    transition: opacity 150ms var(--ease-out);
}

[data-testid="stVegaLiteChart"] svg path:hover,
[data-testid="stVegaLiteChart"] svg rect:hover {
    opacity: 0.86;
}

/* Global Buttons (Tactile 120ms Press / 180ms Hover) */
div.stButton > button,
div.stDownloadButton > button {
    border-radius: var(--radius-md) !important;
    font-weight: 500 !important;
    font-size: 0.86rem !important;
    min-height: 2.35rem;
    padding: 0.44rem 0.95rem !important;
    border: 1px solid var(--border-hairline) !important;
    box-shadow: var(--shadow-card);
    transition:
        transform var(--dur-press) var(--ease-press),
        background-color var(--dur-hover) var(--ease-out),
        border-color var(--dur-hover) var(--ease-out),
        color var(--dur-hover) var(--ease-out),
        box-shadow var(--dur-hover) var(--ease-out) !important;
}

div.stButton > button:hover:not(:disabled),
div.stDownloadButton > button:hover:not(:disabled) {
    transform: translate3d(0, -1px, 0);
    box-shadow: 0 4px 12px -2px rgba(15, 23, 42, 0.08);
}

div.stButton > button:active:not(:disabled),
div.stDownloadButton > button:active:not(:disabled) {
    transform: translate3d(0, 0, 0) scale(0.975);
    box-shadow: var(--shadow-card);
    transition-duration: 90ms !important;
}

div.stButton > button:focus-visible,
div.stDownloadButton > button:focus-visible {
    outline: none !important;
    box-shadow: var(--shadow-focus) !important;
}

div.stButton > button:disabled,
div.stDownloadButton > button:disabled {
    transform: none !important;
    opacity: 0.58;
}

div.stButton > button[kind="primary"],
div.stDownloadButton > button[kind="primary"] {
    background-color: var(--ink-cta) !important;
    color: #FFFFFF !important;
    border-color: var(--ink-cta) !important;
    font-weight: 600 !important;
}

div.stButton > button[kind="primary"]:hover,
div.stDownloadButton > button[kind="primary"]:hover {
    background-color: var(--ink-cta-hover) !important;
    border-color: var(--ink-cta-hover) !important;
}

div.stButton > button[kind="secondary"],
div.stDownloadButton > button[kind="secondary"] {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
}

div.stButton > button[kind="secondary"]:hover,
div.stDownloadButton > button[kind="secondary"]:hover {
    background-color: var(--bg-hover) !important;
    border-color: var(--border-strong) !important;
}

/* Empty States */
.empty-state {
    background: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius-lg);
    padding: 2.25rem 1.4rem;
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
    font-size: var(--text-xs);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin: 1.5rem 0 0.7rem 0;
}

/* ============================================================
   Responsive Breakpoints (Tablet & Mobile)
   ============================================================ */
@media (max-width: 1024px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 0.75rem 1.25rem 3rem 1.25rem !important;
    }
    .st-key-queue_view_strip [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    .st-key-queue_view_strip [data-testid="stColumn"] {
        flex: 1 1 calc(33.33% - 0.4rem) !important;
        min-width: 130px !important;
    }
}

@media (max-width: 768px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 0.5rem 0.9rem 2.5rem 0.9rem !important;
    }
    .swapdel-hero {
        padding: 1rem 0.4rem 1.15rem 0.4rem;
    }
    .st-key-overview_composer,
    .st-key-ticket_composer {
        padding: 0.95rem 1rem 0.9rem 1rem;
        border-radius: var(--radius-lg);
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
    .registry-desc {
        min-height: auto;
    }
    .st-key-queue_view_strip [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.4rem) !important;
        min-width: 115px !important;
    }
}

@media (max-width: 480px) {
    .metric-strip {
        grid-template-columns: 1fr;
    }
    .metric-cell {
        border-right: none;
        border-bottom: 1px solid var(--border-hairline);
    }
    .metric-cell:last-child {
        border-bottom: none;
    }
}

/* Respect OS/Browser Reduced Motion Preferences */
@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation: none !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }

    .saas-card:hover,
    [data-testid="stVerticalBlockBorderWrapper"]:hover,
    .pipeline-node:hover,
    .saas-span-row:hover,
    div.stButton > button:hover,
    div.stButton > button:active,
    div.stDownloadButton > button:hover,
    div.stDownloadButton > button:active,
    .st-key-sidebar_nav div.stButton > button[kind="secondary"]:hover,
    .st-key-sidebar_nav div.stButton > button:active {
        transform: none !important;
    }
}
</style>
"""
