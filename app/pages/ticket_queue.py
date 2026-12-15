"""Ticket Queue page for inspecting routed tickets."""

import streamlit as st

from src.db.database import fetch_tickets


def render() -> None:
    """Render the Ticket Queue page."""
    st.markdown("## Ticket Queue")
    df = fetch_tickets()

    if df.empty:
        st.info("No tickets routed yet. Submit a message on the **New Ticket** page.")
        return

    c1, c2, c3 = st.columns(3)
    dept_filter = c1.multiselect("Department", sorted(df["department"].unique()))
    prio_filter = c2.multiselect("Priority", sorted(df["priority"].unique()))
    review_only = c3.checkbox("Human Review Only")

    filtered = df.copy()
    if dept_filter:
        filtered = filtered[filtered["department"].isin(dept_filter)]
    if prio_filter:
        filtered = filtered[filtered["priority"].isin(prio_filter)]
    if review_only:
        filtered = filtered[filtered["needs_human_review"] == 1]

    display_cols = [
        "id",
        "created_at",
        "department",
        "category",
        "category_confidence",
        "sentiment",
        "priority",
        "needs_human_review",
        "total_latency_ms",
        "message",
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
