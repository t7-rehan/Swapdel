"""Overview page: FreeAI-inspired hero, prominent input, interactive pipeline, and live stats."""

import streamlit as st

from ui.components import get_ticket_service, render_analysis_result, render_pipeline_flow

SAMPLE_MESSAGES = [
    ("Billing (Double Charge)", "I was charged twice on my monthly invoice and need a refund for the duplicate charge."),
    ("Shipping Delay", "My order has been stuck in transit for 7 days with no tracking movement."),
    ("Technical Error", "The export feature fails with a 500 error every time I download my CSV report."),
    ("Account Lockout", "I am locked out of my account and password reset emails never arrive."),
]


def _clear_overview_input() -> None:
    st.session_state["overview_message"] = ""
    st.session_state.pop("overview_last_result", None)


def render() -> None:
    """Render the Swapdel Overview landing experience."""
    service = get_ticket_service()

    st.markdown(
        """
        <div class="swapdel-hero">
            <h1>Where should this customer go?</h1>
            <p>Let AI analyze customer messages, understand their issues and route tickets to the right team.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        top_l, top_r = st.columns([3, 1])
        top_l.markdown("**Customer Message**")
        top_r.markdown(
            '<div style="text-align:right;"><span class="pill pill-blue">Auto-Routing Enabled</span></div>',
            unsafe_allow_html=True,
        )

        message = st.text_area(
            "Customer Message",
            key="overview_message",
            height=130,
            placeholder="Paste a customer complaint or inquiry to analyze category, sentiment, priority, and department...",
            label_visibility="collapsed",
        )

        act_col1, act_col2, _ = st.columns([1.4, 0.9, 3.7])
        analyze_clicked = act_col1.button("Analyze Ticket", type="primary", width="stretch")
        act_col2.button("Clear", type="secondary", on_click=_clear_overview_input, width="stretch")

        st.caption("Sample test messages (not saved to database unless you click Analyze Ticket):")
        ex_cols = st.columns(len(SAMPLE_MESSAGES))
        for idx, (col, (label, sample_text)) in enumerate(zip(ex_cols, SAMPLE_MESSAGES)):
            if col.button(label, key=f"ov_sample_{idx}", width="stretch"):
                st.session_state["overview_message"] = sample_text
                st.rerun()

    if analyze_clicked:
        try:
            with st.status("Running Swapdel AI routing pipeline...", expanded=True) as status:
                st.write("1. Validating customer input & preparing AI Model Router...")
                st.write("2. Executing DeBERTa zero-shot classification & DistilBERT sentiment...")
                res = service.create_ticket(message)
                st.write("3. Applying business rules and persisting ticket to SQLite...")
                status.update(
                    label=f"Ticket #{res['ticket_id']} routed to {res['analysis'].assigned_department}",
                    state="complete",
                    expanded=False,
                )
            st.session_state["overview_last_result"] = res
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Model execution failed: {exc}")

    last_res = st.session_state.get("overview_last_result")
    if last_res:
        st.write("")
        render_analysis_result(last_res["ticket_id"], last_res["analysis"])

    st.write("")
    st.markdown("#### Processing Pipeline")
    render_pipeline_flow(last_res["analysis"] if last_res else None)

    st.write("")
    st.markdown("#### Live Workspace Snapshot")
    stats = service.get_overview_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Saved Tickets", stats["total_tickets"])
    c2.metric("Needs Human Review", stats["needs_review_count"])
    c3.metric(
        "Avg. Inference Latency",
        f"{stats['avg_inference_ms']:.1f} ms" if stats["avg_inference_ms"] is not None else "No runs yet",
    )
    c4.metric("Top Department", stats["top_department"] or "No tickets yet")
