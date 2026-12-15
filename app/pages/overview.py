"""Overview page for Swapdel."""

import streamlit as st

from src.db.database import fetch_tickets


def render() -> None:
    """Render the Swapdel Overview page."""
    st.markdown(
        """
        <div class="swapdel-hero">
            <h1>Every customer message. Routed intelligently.</h1>
            <p>Swapdel combines zero-shot classification, sentiment analysis, and configurable business rules to route support tickets with full observability.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = fetch_tickets()
    total = len(df)
    avg_ms = f"{df['total_latency_ms'].mean():.0f} ms" if total else "—"
    review_rate = f"{(df['needs_human_review'].mean() * 100):.0f}%" if total else "—"
    top_dept = df["department"].mode().iloc[0] if total else "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tickets", total)
    c2.metric("Avg. Pipeline Latency", avg_ms)
    c3.metric("Human Review Rate", review_rate)
    c4.metric("Top Department", top_dept)

    st.markdown("### 6-Step Processing Pipeline")
    steps = [
        ("1. Customer Input", "Validated text"),
        ("2. AI Model Router", "Orchestration"),
        ("3. DeBERTa Classifier", "Zero-shot 6 labels"),
        ("4. DistilBERT Sentiment", "Polarity & score"),
        ("5. Business Rules", "Priority & flags"),
        ("6. Department", "Final assignment"),
    ]
    cols = st.columns(6)
    for col, (title, desc) in zip(cols, steps):
        col.markdown(
            f"""
            <div class="swapdel-step">
                <div class="swapdel-step-title">{title}</div>
                <div class="swapdel-step-meta">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    if st.button("Open New Ticket Workspace →", type="primary"):
        st.session_state["nav_page"] = "New Ticket"
        st.rerun()
