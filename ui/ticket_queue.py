"""Ticket Queue page: search, filters, ticket details, and manual overrides."""

import html
import json

import pandas as pd
import streamlit as st

from config.settings import (
    CATEGORIES,
    DEPARTMENT_MAP,
    HUMAN_REVIEW_STATUSES,
    PRIORITY_LEVELS,
    TICKET_STATUSES,
)
from ui.components import badge_html, get_ticket_service, priority_tone, sentiment_tone


def render() -> None:
    """Render the Ticket Queue page backed by SQLite."""
    service = get_ticket_service()

    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h2 style="margin-bottom:0.25rem;">Ticket Queue</h2>
            <p style="color:#6B7280; margin:0;">Search routed tickets, inspect AI rationale, and manage status or department overrides.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4, f5 = st.columns([2, 1, 1, 1, 1])
    search_q = f1.text_input("Search", placeholder="Search message text or ticket ID...")
    cat_filter = f2.selectbox("Category", ["All"] + CATEGORIES)
    dept_filter = f3.selectbox("Department", ["All"] + sorted(set(DEPARTMENT_MAP.values())))
    prio_filter = f4.selectbox("Priority", ["All"] + PRIORITY_LEVELS)
    status_filter = f5.selectbox("Status", ["All"] + TICKET_STATUSES)

    tickets = service.filter_tickets(
        search_query=search_q or None,
        category=None if cat_filter == "All" else cat_filter,
        department=None if dept_filter == "All" else dept_filter,
        priority=None if prio_filter == "All" else prio_filter,
        ticket_status=None if status_filter == "All" else status_filter,
    )

    if not tickets:
        st.markdown(
            """
            <div class="empty-state">
                <h4>No matching tickets</h4>
                <p>Submit a customer message on <strong>Overview</strong> or <strong>New Ticket</strong>, or clear active filters.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(tickets)
    display_cols = [
        "id",
        "ticket_status",
        "assigned_department",
        "predicted_category",
        "category_model_score",
        "sentiment",
        "suggested_priority",
        "human_review_status",
        "inference_time_ms",
        "created_at",
    ]
    rename_map = {
        "id": "ID",
        "ticket_status": "Status",
        "assigned_department": "Department",
        "predicted_category": "Category",
        "category_model_score": "Category Score",
        "sentiment": "Sentiment",
        "suggested_priority": "Priority",
        "human_review_status": "Review",
        "inference_time_ms": "Latency (ms)",
        "created_at": "Created",
    }
    table_df = df[display_cols].rename(columns=rename_map)
    table_df["Category Score"] = table_df["Category Score"].map(lambda v: f"{v:.3f}")
    table_df["Latency (ms)"] = table_df["Latency (ms)"].map(lambda v: f"{v:.1f}")
    st.dataframe(table_df, width="stretch", hide_index=True)

    st.write("")
    st.markdown("#### Ticket Details & Manual Overrides")
    ticket_ids = [t["id"] for t in tickets]
    selected_id = st.selectbox(
        "Select Ticket ID",
        ticket_ids,
        format_func=lambda tid: f"Ticket #{tid}",
    )

    ticket = service.get_ticket(selected_id)
    if not ticket:
        return

    left, right = st.columns([1.4, 1])
    with left:
        safe_message = html.escape(ticket["original_message"])
        safe_priority_reason = html.escape(ticket["priority_reason"])
        safe_review_note = html.escape(ticket["review_reason"] or "—")
        safe_models = html.escape(ticket["model_ids"])
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-label">Ticket #{ticket['id']} · {ticket['created_at']}</div>
                <p style="margin:0.5rem 0 0.75rem 0; line-height:1.55;">{safe_message}</p>
                <div style="display:flex; gap:0.4rem; flex-wrap:wrap; margin-bottom:0.75rem;">
                    {badge_html(ticket['assigned_department'], 'blue')}
                    {badge_html(ticket['suggested_priority'], priority_tone(ticket['suggested_priority']))}
                    {badge_html(f"{ticket['sentiment']} ({ticket['sentiment_model_score']:.3f})", sentiment_tone(ticket['sentiment']))}
                    {badge_html(ticket['human_review_status'], 'amber' if ticket['human_review_status'] == 'NEEDS_REVIEW' else 'green')}
                </div>
                <div class="saas-meta"><strong>Category:</strong> {ticket['predicted_category']} (model score {ticket['category_model_score']:.3f})</div>
                <div class="saas-meta"><strong>Priority Reason:</strong> {safe_priority_reason}</div>
                <div class="saas-meta"><strong>Review Note:</strong> {safe_review_note}</div>
                <div class="saas-meta"><strong>Models:</strong> <code>{safe_models}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        alt_scores = json.loads(ticket.get("alternative_scores_json") or "[]")
        if alt_scores:
            with st.expander("Alternative Category Scores"):
                for item in alt_scores:
                    st.write(f"- **{item['category']}**: {item['model_score']:.3f}")

    with right:
        with st.container(border=True):
            st.markdown("**Manage Ticket**")
            dept_options = sorted(set(DEPARTMENT_MAP.values()))
            cur_status = ticket["ticket_status"] if ticket["ticket_status"] in TICKET_STATUSES else TICKET_STATUSES[0]
            cur_dept = ticket["assigned_department"] if ticket["assigned_department"] in dept_options else dept_options[0]
            cur_prio = ticket["suggested_priority"] if ticket["suggested_priority"] in PRIORITY_LEVELS else PRIORITY_LEVELS[1]
            cur_rev = ticket["human_review_status"] if ticket["human_review_status"] in HUMAN_REVIEW_STATUSES else HUMAN_REVIEW_STATUSES[0]

            new_status = st.selectbox("Ticket Status", TICKET_STATUSES, index=TICKET_STATUSES.index(cur_status))
            new_dept = st.selectbox("Department Override", dept_options, index=dept_options.index(cur_dept))
            new_prio = st.selectbox("Priority Override", PRIORITY_LEVELS, index=PRIORITY_LEVELS.index(cur_prio))
            new_rev = st.selectbox("Human Review Status", HUMAN_REVIEW_STATUSES, index=HUMAN_REVIEW_STATUSES.index(cur_rev))

            if st.button("Save Changes", type="primary", width="stretch"):
                service.update_ticket_status(ticket["id"], new_status)
                service.update_department(ticket["id"], new_dept)
                service.update_priority(ticket["id"], new_prio)
                service.update_human_review_status(ticket["id"], new_rev)
                st.success(f"Updated Ticket #{ticket['id']}.")
                st.rerun()
