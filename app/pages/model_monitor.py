"""Model Monitor page for latency, confidence, and routing analytics."""

import streamlit as st

from src.db.database import fetch_tickets


def render() -> None:
    """Render the Model Monitor page."""
    st.markdown("## Model Monitor")
    df = fetch_tickets()

    if df.empty:
        st.info("No inference logs yet. Route a ticket first to populate metrics.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Classifier Latency", f"{df['classifier_latency_ms'].mean():.1f} ms")
    c2.metric("Avg Sentiment Latency", f"{df['sentiment_latency_ms'].mean():.1f} ms")
    c3.metric("Avg Category Confidence", f"{df['category_confidence'].mean():.1%}")
    c4.metric("Review Flag Rate", f"{df['needs_human_review'].mean():.1%}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Tickets by Department")
        st.bar_chart(df["department"].value_counts())

    with col_right:
        st.markdown("#### Priority Distribution")
        st.bar_chart(df["priority"].value_counts())
