"""Ticket Queue & Human-in-the-Loop (HITL) Review workspace backed by SQLite."""

import html
import json

import pandas as pd
import streamlit as st

from config.settings import (
    ALL_CATEGORIES,
    DEPARTMENT_MAP,
    PRIORITY_LEVELS,
    SIMILARITY_THRESHOLD,
    TICKET_STATUSES,
)
from ui.components import (
    badge_html,
    escalation_tone,
    get_ticket_service,
    priority_tone,
    render_audit_timeline_panel,
    render_empty_state,
    render_explainability_panel,
    render_html,
    render_kb_solutions_panel,
    render_page_header,
    render_panel_header,
    render_section_header,
    render_similar_tickets_panel,
    sentiment_tone,
    sla_tone,
)

QUEUE_VIEWS = [
    "All Tickets",
    "Critical / SLA At-Risk",
    "Needs Review",
    "Reviewed",
    "AI-Approved",
    "Corrected",
]


def _preview_text(text: str, limit: int = 64) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else f"{clean[: limit - 1]}…"


def _outcome_tone(outcome: str) -> str:
    return {"ACCEPTED": "green", "CORRECTED": "blue", "PENDING": "gray"}.get(outcome, "gray")


def _select_queue_view(view_name: str) -> None:
    st.session_state["queue_view"] = view_name
    st.session_state["queue_page_num"] = 1


def _set_queue_page(page_num: int) -> None:
    st.session_state["queue_page_num"] = max(1, page_num)


def render() -> None:
    """Render the Ticket Queue and Human Review interface."""
    service = get_ticket_service()

    render_page_header(
        "Ticket Queue",
        "Triage flagged tickets, approve or correct AI predictions, and persist human feedback in SQLite.",
        eyebrow="Human-in-the-Loop Operations",
    )

    if flash := st.session_state.pop("queue_flash", None):
        st.success(flash)

    active_view = st.session_state.get("queue_view", "All Tickets")
    if active_view not in QUEUE_VIEWS:
        active_view = "All Tickets"

    with st.container(key="queue_view_bar"):
        view_cols = st.columns([1.0, 1.65, 1.15, 0.95, 1.05, 0.95], vertical_alignment="center")
        for col, view_name in zip(view_cols, QUEUE_VIEWS):
            btn_type = "primary" if view_name == active_view else "secondary"
            col.button(
                view_name,
                key=f"qview_{view_name}",
                type=btn_type,
                on_click=_select_queue_view,
                args=(view_name,),
                width="stretch",
            )

    with st.container(border=True):
        render_panel_header(
            "Queue Filters",
            "Filter persisted tickets by text, predicted/final category, department, priority, or workflow status",
        )
        f1, f2, f3, f4, f5 = st.columns([2, 1, 1, 1, 1], vertical_alignment="bottom")
        search_q = f1.text_input("Search", placeholder="Search message or ticket ID...")
        cat_filter = f2.selectbox("Category", ["All"] + ALL_CATEGORIES)
        dept_filter = f3.selectbox("Department", ["All"] + sorted(set(DEPARTMENT_MAP.values())))
        prio_filter = f4.selectbox("Priority", ["All"] + PRIORITY_LEVELS)
        status_filter = f5.selectbox("Status", ["All"] + TICKET_STATUSES)

    review_status_arg = None
    review_outcome_arg = None
    if active_view == "Needs Review":
        review_status_arg = "NEEDS_REVIEW"
    elif active_view == "Reviewed":
        review_status_arg = "REVIEWED"
    elif active_view == "AI-Approved":
        review_status_arg = "AUTO_APPROVED"
    elif active_view == "Corrected":
        review_outcome_arg = "CORRECTED"

    filter_sig = (
        active_view,
        search_q or "",
        cat_filter,
        dept_filter,
        prio_filter,
        status_filter,
    )
    if st.session_state.get("queue_filter_sig") != filter_sig:
        st.session_state["queue_filter_sig"] = filter_sig
        st.session_state["queue_page_num"] = 1

    queue_head_slot = st.container()
    pg_col1, pg_col2, pg_col3, pg_col4 = st.columns([1.2, 2.2, 0.8, 0.8], vertical_alignment="bottom")
    page_size = pg_col1.selectbox(
        "Rows per page",
        [25, 50, 100],
        index=0,
        key="queue_page_size",
    )
    current_page = max(1, int(st.session_state.get("queue_page_num", 1)))

    sla_targets = service.get_sla_targets()
    if active_view == "Critical / SLA At-Risk":
        all_filtered = service.filter_tickets(
            search_query=search_q or None,
            category=None if cat_filter == "All" else cat_filter,
            department=None if dept_filter == "All" else dept_filter,
            priority=None if prio_filter == "All" else prio_filter,
            ticket_status=None if status_filter == "All" else status_filter,
            human_review_status=review_status_arg,
            review_outcome=review_outcome_arg,
        )
        all_sla = {
            t["id"]: service.get_ticket_sla(t, sla_targets=sla_targets)
            for t in all_filtered
        }
        matching_risk = [
            t
            for t in all_filtered
            if t["suggested_priority"] == "Critical"
            or all_sla[t["id"]]["sla_status"] in ("Overdue", "Approaching")
            or all_sla[t["id"]]["escalation_status"] in ("Escalated", "Recommended")
        ]
        total_matches = len(matching_risk)
        total_pages = max(1, (total_matches + page_size - 1) // page_size)
        current_page = min(current_page, total_pages)
        st.session_state["queue_page_num"] = current_page
        offset = (current_page - 1) * page_size
        tickets = matching_risk[offset : offset + page_size]
        sla_by_id = {t["id"]: all_sla[t["id"]] for t in tickets}
    else:
        offset = (current_page - 1) * page_size
        tickets, total_matches = service.filter_tickets_paginated(
            search_query=search_q or None,
            category=None if cat_filter == "All" else cat_filter,
            department=None if dept_filter == "All" else dept_filter,
            priority=None if prio_filter == "All" else prio_filter,
            ticket_status=None if status_filter == "All" else status_filter,
            human_review_status=review_status_arg,
            review_outcome=review_outcome_arg,
            limit=page_size,
            offset=offset,
        )
        total_pages = max(1, (total_matches + page_size - 1) // page_size)
        if current_page > total_pages:
            current_page = total_pages
            offset = (current_page - 1) * page_size
            tickets, total_matches = service.filter_tickets_paginated(
                search_query=search_q or None,
                category=None if cat_filter == "All" else cat_filter,
                department=None if dept_filter == "All" else dept_filter,
                priority=None if prio_filter == "All" else prio_filter,
                ticket_status=None if status_filter == "All" else status_filter,
                human_review_status=review_status_arg,
                review_outcome=review_outcome_arg,
                limit=page_size,
                offset=offset,
            )
        st.session_state["queue_page_num"] = current_page
        sla_by_id = {
            t["id"]: service.get_ticket_sla(t, sla_targets=sla_targets)
            for t in tickets
        }

    start_idx = offset + 1 if total_matches > 0 else 0
    end_idx = min(offset + len(tickets), total_matches)
    with queue_head_slot:
        render_section_header(
            "Queue Records",
            f"Showing {start_idx}–{end_idx} of {total_matches} ticket(s) · Page {current_page} / {total_pages}",
        )
    pg_col2.caption(f"View: **{active_view}**")
    pg_col3.button(
        "← Prev",
        key="queue_prev_page",
        disabled=(current_page <= 1),
        on_click=_set_queue_page,
        args=(current_page - 1,),
        width="stretch",
    )
    pg_col4.button(
        "Next →",
        key="queue_next_page",
        disabled=(current_page >= total_pages),
        on_click=_set_queue_page,
        args=(current_page + 1,),
        width="stretch",
    )

    if not tickets:
        render_empty_state(
            f'No tickets in "{active_view}"',
            "Analyze a message on Overview or New Ticket, or switch queue views/filters above.",
        )
        return

    df = pd.DataFrame(tickets)
    df["message_preview"] = df["original_message"].map(_preview_text)
    df["sla_status"] = df["id"].map(lambda tid: sla_by_id[tid]["sla_status"])
    df["time_remaining"] = df["id"].map(lambda tid: sla_by_id[tid]["time_remaining_label"])
    df["escalation_state"] = df["id"].map(lambda tid: sla_by_id[tid]["escalation_status"])
    if "final_category" not in df.columns:
        df["final_category"] = df["predicted_category"]
    if "review_outcome" not in df.columns:
        df["review_outcome"] = "PENDING"
    if "language_name" not in df.columns:
        df["language_name"] = "English"

    display_cols = [
        "id",
        "ticket_status",
        "language_name",
        "message_preview",
        "predicted_category",
        "final_category",
        "assigned_department",
        "suggested_priority",
        "sla_status",
        "time_remaining",
        "escalation_state",
        "human_review_status",
        "review_outcome",
    ]
    table_df = df[display_cols].rename(
        columns={
            "id": "ID",
            "ticket_status": "Status",
            "language_name": "Language",
            "message_preview": "Customer Message",
            "predicted_category": "AI Category",
            "final_category": "Final Category",
            "assigned_department": "Department",
            "suggested_priority": "Priority",
            "sla_status": "SLA",
            "time_remaining": "Remaining",
            "escalation_state": "Escalation",
            "human_review_status": "Review",
            "review_outcome": "Outcome",
        }
    )

    st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        column_config={
            "ID": st.column_config.NumberColumn(width="small"),
            "Status": st.column_config.TextColumn(width="small"),
            "Customer Message": st.column_config.TextColumn(width="large"),
            "Priority": st.column_config.TextColumn(width="small"),
            "SLA": st.column_config.TextColumn(width="small"),
            "Outcome": st.column_config.TextColumn(width="small"),
        },
    )

    render_section_header(
        "Human Review & Feedback",
        "Inspect original immutable AI predictions and apply overrides or SLA escalations",
    )
    ticket_ids = [t["id"] for t in tickets]
    sel_col, _ = st.columns([1.4, 2.6])
    selected_id = sel_col.selectbox(
        "Select Ticket to Review",
        ticket_ids,
        format_func=lambda tid: f"Ticket #{tid}",
        label_visibility="collapsed",
    )

    ticket = next((t for t in tickets if int(t["id"]) == int(selected_id)), None)
    if ticket is None:
        ticket = service.get_ticket(selected_id)
    if not ticket:
        return

    orig_dept = ticket.get("original_department") or ticket["assigned_department"]
    orig_prio = ticket.get("original_priority") or ticket["suggested_priority"]
    final_cat = ticket.get("final_category") or ticket["predicted_category"]
    outcome = ticket.get("review_outcome") or "PENDING"
    reviewer_notes_val = ticket.get("reviewer_notes") or ""
    reviewed_at_val = ticket.get("reviewed_at")

    left, right = st.columns([1.35, 1])
    with left:
        safe_message = html.escape(ticket["original_message"])
        safe_priority_reason = html.escape(ticket["priority_reason"])
        safe_review_reason = html.escape(ticket.get("review_reason") or "Flagged for standard review")
        safe_notes = html.escape(reviewer_notes_val) if reviewer_notes_val else "—"
        status_tone = {"New": "blue", "In Progress": "amber", "Resolved": "green"}.get(
            ticket["ticket_status"], "gray"
        )
        review_badge_tone = (
            "amber"
            if ticket["human_review_status"] == "NEEDS_REVIEW"
            else ("blue" if ticket["human_review_status"] == "REVIEWED" else "green")
        )

        lang_name = ticket.get("language_name") or "English"
        lang_code = ticket.get("detected_language") or "en"
        trans_msg = ticket.get("translated_message") or ""
        trans_model = ticket.get("translation_model_id") or ""
        ticket_sla = sla_by_id.get(ticket["id"]) or service.get_ticket_sla(
            ticket, sla_targets=sla_targets
        )
        urgency_signals = json.loads(ticket.get("urgency_signals_json") or "[]")
        urgency_evidence = json.loads(ticket.get("urgency_evidence_json") or "[]")
        priority_basis = ticket.get("priority_basis") or "Deterministic Business Rule"
        priority_conf_note = ticket.get("priority_confidence_note") or ""
        signals_str = ", ".join(urgency_signals) if urgency_signals else "None triggered"
        evidence_str = ", ".join(f'"{e}"' for e in urgency_evidence) if urgency_evidence else "None (sentiment excluded)"
        trans_html = (
            f'<div class="saas-meta ui-subcard">'
            f'<strong>English Translation (Agent Aid · {html.escape(trans_model)}):</strong> {html.escape(trans_msg)}</div>'
            if trans_msg
            else ""
        )

        render_html(
            f"""
            <div class="saas-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div class="saas-label">Ticket #{ticket['id']} &middot; Created {html.escape(str(ticket['created_at']))} UTC</div>
                    <div style="display:flex; gap:0.35rem; flex-wrap:wrap;">
                        {badge_html(f"{lang_name} ({lang_code})", "gray")}
                        {badge_html(ticket['ticket_status'], status_tone)}
                        {badge_html(f"SLA: {ticket_sla['sla_status']}", sla_tone(ticket_sla['sla_status']))}
                        {badge_html(f"Escalation: {ticket_sla['escalation_status']}", escalation_tone(ticket_sla['escalation_status']))}
                        {badge_html(ticket['human_review_status'], review_badge_tone)}
                        {badge_html(outcome, _outcome_tone(outcome))}
                    </div>
                </div>
                <p style="margin:0.7rem 0 0.65rem 0; line-height:1.58; color:var(--text-primary);">{safe_message}</p>
                {trans_html}
                <div style="display:flex; gap:0.4rem; flex-wrap:wrap; margin-bottom:0.85rem;">
                    {badge_html(ticket['assigned_department'], 'blue')}
                    {badge_html(f"{ticket['suggested_priority']} Priority", priority_tone(ticket['suggested_priority']))}
                    {badge_html(f"{ticket['sentiment']} ({ticket['sentiment_model_score']:.3f})", sentiment_tone(ticket['sentiment']))}
                </div>
                <div class="saas-meta"><strong>AI Prediction (Immutable):</strong> {html.escape(ticket['predicted_category'])} &middot; score <code>{ticket['category_model_score']:.3f}</code></div>
                <div class="saas-meta"><strong>AI Suggested Routing:</strong> {html.escape(orig_dept)} &middot; {html.escape(orig_prio)} Priority ({safe_priority_reason})</div>
                <div class="saas-meta"><strong>Urgency Evidence &amp; Basis:</strong> {html.escape(signals_str)} · Evidence: {html.escape(evidence_str)} · {html.escape(priority_basis)} ({html.escape(priority_conf_note)})</div>
                <div class="saas-meta"><strong>SLA Target &amp; Deadline:</strong> {ticket_sla['target_hours']:g}h demo target · Deadline <code>{html.escape(ticket_sla['response_deadline'])} UTC</code> · {html.escape(ticket_sla['time_remaining_label'])} · Awaiting Response: {'Yes' if ticket_sla['awaiting_response'] else 'No'}</div>
                <div class="saas-meta"><strong>Human Review Reason:</strong> {safe_review_reason}</div>
                <hr class="saas-divider" />
                <div class="saas-meta"><strong>Final Category:</strong> {html.escape(final_cat)} &middot; <strong>Final Dept:</strong> {html.escape(ticket['assigned_department'])} &middot; <strong>Final Priority:</strong> {html.escape(ticket['suggested_priority'])}</div>
                <div class="saas-meta"><strong>Reviewer Notes:</strong> {safe_notes}</div>
                <div class="saas-meta"><strong>Reviewed At:</strong> {html.escape(str(reviewed_at_val)) if reviewed_at_val else 'Not reviewed yet'}</div>
            </div>
            """
        )

        alt_scores = json.loads(ticket.get("alternative_scores_json") or "[]")
        if alt_scores:
            alt_exp = st.expander(
                "Expand alternative AI category scores",
                expanded=False,
                key=f"queue_alt_scores_exp_{ticket['id']}",
                on_change="rerun",
            )
            if alt_exp.open:
                with alt_exp:
                    st.markdown(
                        "\n".join(
                            f"- **{item['category']}**: `{item['model_score']:.3f}`"
                            for item in alt_scores
                        )
                    )

    with right:
        with st.container(border=True):
            render_panel_header(
                "Review & Override Controls",
                "Approve AI classification or record corrected team, priority, and status",
            )
            dept_options = sorted(set(DEPARTMENT_MAP.values()))
            cat_options = ALL_CATEGORIES

            cur_cat = final_cat if final_cat in cat_options else cat_options[0]
            cur_dept = (
                ticket["assigned_department"]
                if ticket["assigned_department"] in dept_options
                else dept_options[0]
            )
            cur_prio = (
                ticket["suggested_priority"]
                if ticket["suggested_priority"] in PRIORITY_LEVELS
                else "Medium"
            )
            cur_status = (
                ticket["ticket_status"]
                if ticket["ticket_status"] in TICKET_STATUSES
                else TICKET_STATUSES[0]
            )

            notes_input = st.text_area(
                "Reviewer Notes",
                value=reviewer_notes_val,
                key=f"rev_notes_{ticket['id']}",
                height=80,
                placeholder="Explain approval or correction for future evaluation...",
            )

            if st.button(
                "Approve AI Classification",
                key=f"approve_ai_{ticket['id']}",
                type="secondary",
                width="stretch",
            ):
                service.submit_human_review(
                    ticket_id=ticket["id"],
                    reviewer_notes=notes_input,
                    approve_ai=True,
                )
                st.session_state.pop("_tq_panel_memo", None)
                st.session_state["queue_flash"] = (
                    f"Approved AI prediction for Ticket #{ticket['id']}."
                )
                st.rerun()

            st.markdown('<div class="composer-divider"></div>', unsafe_allow_html=True)

            new_cat = st.selectbox(
                "Final Category",
                cat_options,
                index=cat_options.index(cur_cat),
                key=f"rev_cat_{ticket['id']}",
            )
            new_dept = st.selectbox(
                "Final Department",
                dept_options,
                index=dept_options.index(cur_dept),
                key=f"rev_dept_{ticket['id']}",
            )
            new_prio = st.selectbox(
                "Updated Priority",
                PRIORITY_LEVELS,
                index=PRIORITY_LEVELS.index(cur_prio),
                key=f"rev_prio_{ticket['id']}",
            )
            new_status = st.selectbox(
                "Ticket Status",
                TICKET_STATUSES,
                index=TICKET_STATUSES.index(cur_status),
                key=f"rev_status_{ticket['id']}",
            )

            if st.button(
                "Save Review & Mark Reviewed",
                key=f"save_review_{ticket['id']}",
                type="primary",
                width="stretch",
            ):
                updated = service.submit_human_review(
                    ticket_id=ticket["id"],
                    final_category=new_cat,
                    final_department=new_dept,
                    final_priority=new_prio,
                    ticket_status=new_status,
                    reviewer_notes=notes_input,
                    approve_ai=False,
                )
                st.session_state.pop("_tq_panel_memo", None)
                st.session_state["queue_flash"] = (
                    f"Ticket #{ticket['id']} marked REVIEWED ({updated['review_outcome']})."
                )
                st.rerun()

            st.markdown('<div class="composer-divider"></div>', unsafe_allow_html=True)
            sla_b1, sla_b2 = st.columns(2)
            if sla_b1.button(
                "Mark Response Sent",
                key=f"mark_resp_{ticket['id']}",
                type="secondary",
                width="stretch",
            ):
                service.mark_ticket_responded(ticket["id"], ticket_status="In Progress")
                st.session_state.pop("_tq_panel_memo", None)
                st.session_state["queue_flash"] = (
                    f"Recorded initial agent response for Ticket #{ticket['id']}."
                )
                st.rerun()
            if sla_b2.button(
                "Escalate Ticket",
                key=f"escalate_t_{ticket['id']}",
                type="secondary",
                width="stretch",
            ):
                service.escalate_ticket(ticket["id"], escalation_status="Escalated")
                st.session_state.pop("_tq_panel_memo", None)
                st.session_state["queue_flash"] = (
                    f"Escalated Ticket #{ticket['id']} under SLA policy."
                )
                st.rerun()

    # --- Semantic Duplicate, KB, Explainability & Audit Panels (Scoped Fragment) ---
    _render_ticket_insights_fragment(service, int(ticket["id"]), initial_ticket=ticket)


@st.fragment
def _render_ticket_insights_fragment(
    service, ticket_id: int, initial_ticket: dict | None = None
) -> None:
    """Scoped fragment so duplicate checks, threshold tweaks, and attribution stay fast."""
    ticket = initial_ticket if initial_ticket is not None else service.get_ticket(ticket_id)
    if not ticket:
        return

    c_sim_ctrl1, c_sim_ctrl2 = st.columns([2, 1], vertical_alignment="bottom")
    q_threshold = c_sim_ctrl1.slider(
        "Similarity threshold for duplicate check",
        min_value=0.30,
        max_value=0.95,
        value=SIMILARITY_THRESHOLD,
        step=0.05,
        key=f"queue_sim_thresh_{ticket['id']}",
    )
    stale_count = service.count_stale_embeddings()
    if stale_count > 0:
        if c_sim_ctrl2.button(
            f"Generate/Refresh Embeddings ({stale_count})",
            key="queue_regen_emb",
            width="stretch",
        ):
            with st.spinner("Updating ticket embeddings..."):
                service.ensure_all_embeddings()
            st.session_state.pop("_tq_panel_memo", None)
            st.session_state["queue_flash"] = f"Updated embeddings for {stale_count} ticket(s)."
            st.rerun(scope="fragment")

    kb_sig = len(service.list_kb_documents())
    memo_key = (
        int(ticket["id"]),
        str(ticket.get("updated_at") or ""),
        str(ticket.get("duplicate_status") or ""),
        str(ticket.get("duplicate_of_ticket_id") or ""),
        round(float(q_threshold), 2),
        stale_count,
        kb_sig,
    )
    memo = st.session_state.get("_tq_panel_memo")
    if memo and memo.get("key") == memo_key:
        similar = memo["similar"]
        kb_res = memo["kb_res"]
        expl = memo["expl"]
        audit_events = memo["audit_events"]
    else:
        similar = service.find_similar_tickets(
            ticket["id"], similarity_threshold=q_threshold, auto_backfill=False
        )
        kb_res = service.retrieve_kb_for_ticket(ticket)
        expl = service.get_ticket_explainability(ticket["id"])
        audit_events = service.get_ticket_audit_trail(ticket["id"])
        st.session_state["_tq_panel_memo"] = {
            "key": memo_key,
            "similar": similar,
            "kb_res": kb_res,
            "expl": expl,
            "audit_events": audit_events,
        }

    render_similar_tickets_panel(
        similar_tickets=similar,
        threshold=q_threshold,
        key_prefix="queue",
        service=service,
        current_ticket=ticket,
        rerun_scope="fragment",
    )

    render_kb_solutions_panel(kb_res, key_prefix=f"queue_{ticket['id']}")

    # --- Model-Native AI Explainability & Append-Only Chronological Audit Trail ---
    render_explainability_panel(expl, key_prefix=f"queue_expl_{ticket['id']}")
    if expl.get("attribution_status") == "deferred":
        if st.button(
            "Run Model-Native Span Attribution →",
            key=f"queue_run_attr_{ticket['id']}",
            type="secondary",
        ):
            with st.spinner("Measuring span-level occlusion attribution against active model..."):
                service.explain_ticket_with_attribution(ticket["id"], actor="agent")
            st.session_state.pop("_tq_panel_memo", None)
            st.session_state["queue_flash"] = (
                f"Computed model-native span attribution for Ticket #{ticket['id']}."
            )
            st.rerun(scope="fragment")

    render_audit_timeline_panel(audit_events, ticket_id=ticket["id"], expanded=False)
