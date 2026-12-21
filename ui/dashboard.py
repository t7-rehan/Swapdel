"""Overview page: centerpiece AI prompt composer, connected pipeline, and HITL analytics."""

import pandas as pd
import streamlit as st

from ui.components import (
    get_ticket_service,
    render_analysis_result,
    render_html,
    render_metric_strip,
    render_pipeline_flow,
)

SAMPLE_MESSAGES = [
    ("EN · Double charge", "My payment was deducted twice for the same order."),
    ("HI · Billing (Hindi)", "मेरे ऑर्डर के लिए पैसे दो बार काट लिए गए हैं, कृपया जांच करें।"),
    ("MR · Delivery (Marathi)", "डिलिव्हरीची तारीख निघून गेली तरी माझे पार्सल अजून आलेले नाही."),
    ("EN · Login crash", "The application crashes whenever I try to log into my account."),
]


def _set_overview_sample(sample_text: str) -> None:
    st.session_state["overview_message"] = sample_text


def _clear_overview_input() -> None:
    st.session_state["overview_message"] = ""
    st.session_state.pop("overview_last_result", None)


def _jump_to_queue(queue_view: str) -> None:
    st.session_state["queue_view"] = queue_view
    st.session_state["active_page"] = "Ticket Queue"


def render() -> None:
    """Render the Swapdel Overview homepage with HITL queue and feedback analytics."""
    service = get_ticket_service()

    render_html(
        """
        <div class="swapdel-hero">
            <div class="hero-eyebrow">AI Ticket Triage &middot; English &middot; Hindi &middot; Marathi</div>
            <h1>Where should this customer go?</h1>
            <p>Let AI understand customer issues, analyze sentiment and intelligently route support tickets to the right team.</p>
        </div>
        """
    )

    with st.container(key="overview_composer"):
        render_html(
            """
            <div class="composer-header">
                <span class="composer-label">Customer Message</span>
                <span class="pill pill-blue">Auto-Routing Active</span>
            </div>
            """
        )

        message = st.text_area(
            "Customer Message",
            key="overview_message",
            height=125,
            placeholder="Describe a customer issue, complaint, or question to route it to the right support team...",
            label_visibility="collapsed",
        )

        st.markdown('<div class="composer-divider"></div>', unsafe_allow_html=True)

        left_act, right_clear, right_submit = st.columns([3.3, 0.85, 1.45])
        with left_act:
            with st.container(key="sample_chips"):
                chip_cols = st.columns(len(SAMPLE_MESSAGES))
                for idx, (col, (chip_label, sample_text)) in enumerate(
                    zip(chip_cols, SAMPLE_MESSAGES)
                ):
                    col.button(
                        chip_label,
                        key=f"ov_sample_{idx}",
                        on_click=_set_overview_sample,
                        args=(sample_text,),
                        width="stretch",
                    )

        right_clear.button(
            "Clear",
            type="secondary",
            on_click=_clear_overview_input,
            width="stretch",
        )
        analyze_clicked = right_submit.button(
            "Analyze Ticket →",
            type="primary",
            width="stretch",
        )
        translate_opt = st.checkbox(
            "Generate optional English translation for Hindi/Marathi tickets (preserves original text)",
            value=False,
            key="overview_translate_opt",
        )
        st.caption("Example pills prefill sample text for testing without saving until you click Analyze Ticket.")

    if analyze_clicked:
        try:
            with st.status("Running Swapdel multilingual routing pipeline...", expanded=True) as status:
                st.write("1. Detecting language & selecting appropriate AI models...")
                st.write("2. Running classification & sentiment analysis...")
                res = service.create_ticket(message, translate_to_english=translate_opt)
                st.write("3. Applying business rules and saving to SQLite...")
                status.update(
                    label=f"Ticket #{res['ticket_id']} ({res['analysis'].language_name}) routed to {res['analysis'].assigned_department}",
                    state="complete",
                    expanded=False,
                )
            st.session_state["overview_last_result"] = res
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Model execution failed: {exc}")

    last_res = st.session_state.get("overview_last_result")
    if last_res:
        render_analysis_result(last_res["ticket_id"], last_res["analysis"])

    st.markdown('<div class="section-kicker">Processing Pipeline</div>', unsafe_allow_html=True)
    render_pipeline_flow(last_res["analysis"] if last_res else None)

    st.markdown('<div class="section-kicker">Human Review Queue & Workspace Snapshot</div>', unsafe_allow_html=True)
    analytics = service.get_review_analytics()
    render_metric_strip(
        [
            {
                "label": "Needs Review",
                "value": str(analytics["needs_review_count"]),
                "meta": "Uncertain predictions queued",
            },
            {
                "label": "AI-Approved",
                "value": str(analytics["auto_approved_count"]),
                "meta": "Passed score thresholds",
            },
            {
                "label": "Reviewed",
                "value": str(analytics["reviewed_count"]),
                "meta": f"{analytics['accepted_count']} accepted · {analytics['corrected_count']} corrected",
            },
            {
                "label": "Total Tickets",
                "value": str(analytics["total_tickets"]),
                "meta": "Persisted in SQLite",
            },
        ]
    )

    q_col1, q_col2, _ = st.columns([1.4, 1.4, 3.2])
    q_col1.button(
        "Open Needs Review Queue →",
        key="ov_open_needs_review",
        type="secondary",
        on_click=_jump_to_queue,
        args=("Needs Review",),
        width="stretch",
    )
    q_col2.button(
        "Inspect Corrected Tickets →",
        key="ov_open_corrected",
        type="secondary",
        on_click=_jump_to_queue,
        args=("Corrected",),
        width="stretch",
    )

    st.markdown('<div class="section-kicker">Feedback & Evaluation Analytics</div>', unsafe_allow_html=True)
    if analytics["total_tickets"] == 0:
        render_html(
            """
            <div class="empty-state">
                <h4>No ticket or review feedback data yet</h4>
                <p>Analyze a message above and review tickets in <strong>Ticket Queue</strong> to populate acceptance rates and category correction telemetry.</p>
            </div>
            """
        )
        return

    acc_pct_str = (
        f"{analytics['accepted_pct']:.1f}%"
        if analytics["accepted_pct"] is not None
        else "No reviews yet"
    )
    corr_pct_str = (
        f"{analytics['corrected_pct']:.1f}%"
        if analytics["corrected_pct"] is not None
        else "No reviews yet"
    )
    conf_acc_str = (
        f"{analytics['avg_conf_accepted']:.3f}"
        if analytics["avg_conf_accepted"] is not None
        else "—"
    )
    conf_corr_str = (
        f"{analytics['avg_conf_corrected']:.3f}"
        if analytics["avg_conf_corrected"] is not None
        else "—"
    )

    col_l, col_r = st.columns(2)
    with col_l:
        render_html(
            f"""
            <div class="saas-card">
                <div class="saas-label">Human Feedback Summary</div>
                <div class="saas-value">{acc_pct_str} Accepted &middot; {corr_pct_str} Corrected</div>
                <div class="saas-meta">Avg. AI score (Accepted predictions): <strong>{conf_acc_str}</strong></div>
                <div class="saas-meta">Avg. AI score (Corrected predictions): <strong>{conf_corr_str}</strong></div>
                <div class="saas-meta" style="margin-top:0.65rem;">
                    Corrections are logged in SQLite (<code>ticket_feedback</code>) strictly as evaluation data for future improvements—models are never retrained automatically.
                </div>
            </div>
            """
        )

    with col_r:
        with st.container(border=True):
            st.markdown("**Departments & Most Corrected Categories**")
            if analytics["top_departments"]:
                st.caption("Ticket volume by final assigned department")
                dept_df = pd.DataFrame(analytics["top_departments"]).rename(
                    columns={"department": "Department", "tickets": "Tickets"}
                )
                st.dataframe(dept_df, width="stretch", hide_index=True)

            if analytics["most_corrected_categories"]:
                st.caption("Most frequently corrected original AI categories")
                corr_df = pd.DataFrame(analytics["most_corrected_categories"]).rename(
                    columns={"category": "Original AI Category", "corrections": "Corrections"}
                )
                st.dataframe(corr_df, width="stretch", hide_index=True)
            else:
                st.caption("No category corrections recorded yet.")
