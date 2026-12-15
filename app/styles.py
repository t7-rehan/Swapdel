"""Custom CSS for Swapdel's minimalist light-mode AI SaaS interface."""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #FAFAFA;
    color: #111827;
}

.block-container {
    max-width: 1060px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

.swapdel-hero {
    text-align: center;
    padding: 1.5rem 0 1rem 0;
}

.swapdel-hero h1 {
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #111827;
    margin-bottom: 0.4rem;
}

.swapdel-hero p {
    font-size: 1.05rem;
    color: #6B7280;
    margin: 0 auto;
    max-width: 600px;
}

.swapdel-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
    margin-bottom: 1rem;
}

.swapdel-step {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    text-align: center;
    height: 100%;
}

.swapdel-step-title {
    font-size: 0.78rem;
    font-weight: 600;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}

.swapdel-step-value {
    font-size: 0.98rem;
    font-weight: 600;
    color: #111827;
}

.swapdel-step-meta {
    font-size: 0.78rem;
    color: #6B7280;
    margin-top: 0.25rem;
}

.pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 600;
}

.pill-blue { background: #EFF6FF; color: #2563EB; }
.pill-green { background: #ECFDF5; color: #059669; }
.pill-amber { background: #FFFBEB; color: #D97706; }
.pill-red { background: #FEF2F2; color: #DC2626; }
.pill-gray { background: #F3F4F6; color: #374151; }

div.stButton > button[kind="primary"] {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.25rem;
    font-weight: 600;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #1D4ED8;
}
</style>
"""
