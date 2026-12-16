"""New Ticket page: dedicated ticket submission, execution status, and full result cards."""

import streamlit as st

from config.settings import CLASSIFIER_MODEL_ID, SENTIMENT_MODEL_ID
from ui.components import get_ticket_service, render_analysis_result, render_pipeline_flow


def render() -> None:
    """Render the dedicated New Ticket analysis page."""
    service = get_ticket_service()

    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h2 style="margin-bottom:0.25rem;">New Ticket Analysis</h2>
            <p style="color:#6B7280; margin:0;">Submit a customer message for live zero-shot classification, sentiment analysis, and department routing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        message = st.text_area(
            "Customer Complaint or Inquiry",
            key="new_ticket_input",
            height=150,
            placeholder="Describe the customer's issue (5 to 2000 characters)...",
        )

        col_submit, col_clear, _ = st.columns([1.5, 0.9, 3.6])
        submitted = col_submit.button("Submit & Analyze Ticket", type="primary", width="stretch")
        if col_clear.button("Reset", type="secondary", width="stretch"):
            st.session_state["new_ticket_input"] = ""
            st.session_state.pop("new_ticket_last_result", None)
            st.rerun()

    if submitted:
        try:
            with st.status("Executing AI ticket routing...", expanded=True) as status:
                st.write(f"• Model Router initialized")
                st.write(f"• Running Zero-Shot Classification: `{CLASSIFIER_MODEL_ID}`")
                st.write(f"• Running Sentiment Analysis: `{SENTIMENT_MODEL_ID}`")
                result = service.create_ticket(message)
                st.write(f"• Saved Ticket #{result['ticket_id']} to SQLite")
                status.update(
                    label=f"Analysis complete — Routed to {result['analysis'].assigned_department}",
                    state="complete",
                    expanded=False,
                )
            st.session_state["new_ticket_last_result"] = result
            st.success(f"Ticket #{result['ticket_id']} analyzed and stored.")
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Inference error: {exc}")

    last_res = st.session_state.get("new_ticket_last_result")
    if last_res:
        st.write("")
        render_analysis_result(last_res["ticket_id"], last_res["analysis"])
        st.write("")
        st.markdown("##### Execution Pipeline Trace")
        render_pipeline_flow(last_res["analysis"])
    else:
        st.write("")
        st.markdown(
            """
            <div class="empty-state">
                <h4>Ready for ticket inference</h4>
                <p>Enter a customer message above and click <strong>Submit & Analyze Ticket</strong> to run DeBERTa and DistilBERT.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
