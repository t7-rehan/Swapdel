"""New Ticket page: focused ticket submission, live execution progress, and result layout."""

import streamlit as st

from config.settings import CLASSIFIER_MODEL_ID, SENTIMENT_MODEL_ID, SIMILARITY_THRESHOLD
from ui.components import (
    get_ticket_service,
    render_analysis_result,
    render_audit_timeline_panel,
    render_html,
    render_kb_solutions_panel,
    render_page_header,
    render_pipeline_flow,
    render_routing_strategy_selector,
    render_similar_tickets_panel,
)


def _reset_new_ticket() -> None:
    st.session_state["new_ticket_input"] = ""
    st.session_state.pop("new_ticket_last_result", None)


def render() -> None:
    """Render the dedicated New Ticket analysis workspace."""
    service = get_ticket_service()

    render_page_header(
        "New Ticket",
        "Submit English, Hindi, or Marathi messages for automatic language detection, model routing, and duplicate checks.",
        eyebrow="Multilingual Ticket Triage",
    )

    with st.container(key="ticket_composer"):
        render_html(
            """
            <div class="composer-header">
                <span class="composer-label">Customer Complaint or Inquiry (EN / HI / MR)</span>
                <span class="pill pill-gray">5 – 2000 characters</span>
            </div>
            """
        )

        message = st.text_area(
            "Customer Complaint or Inquiry",
            key="new_ticket_input",
            height=145,
            placeholder="Paste a customer message in English, Hindi (हिन्दी), or Marathi (मराठी)...",
            label_visibility="collapsed",
        )

        st.markdown('<div class="composer-divider"></div>', unsafe_allow_html=True)

        opt_thresh, opt_lang, opt_strat, opt_tr = st.columns(
            [1.35, 1.05, 1.25, 1.1], vertical_alignment="bottom"
        )
        sim_threshold = opt_thresh.slider(
            "Duplicate similarity threshold",
            min_value=0.30,
            max_value=0.95,
            value=SIMILARITY_THRESHOLD,
            step=0.05,
            key="new_ticket_sim_threshold",
        )
        nt_lang_choice = opt_lang.selectbox(
            "Language",
            ["Auto-Detect", "en (English)", "hi (Hindi)", "mr (Marathi)"],
            index=0,
            key="new_ticket_lang_override",
        )
        nt_lang_override = (
            None if nt_lang_choice == "Auto-Detect" else nt_lang_choice.split(" ")[0]
        )
        with opt_strat:
            nt_strategy = render_routing_strategy_selector(service, "new_ticket")
        translate_opt = opt_tr.checkbox(
            "Translate HI/MR → EN",
            value=True,
            key="new_ticket_translate",
            help="Generates an optional English translation for agents while keeping the original message intact.",
        )

        st.markdown('<div class="composer-divider"></div>', unsafe_allow_html=True)
        act_note, col_reset, col_submit = st.columns(
            [3.2, 0.85, 1.35], vertical_alignment="center"
        )
        act_note.caption(
            "Runs classification, sentiment analysis, urgency rules, KB search, and duplicate check."
        )
        col_reset.button("Reset", type="secondary", on_click=_reset_new_ticket, width="stretch")
        submitted = col_submit.button("Submit & Analyze →", type="primary", width="stretch")

    if submitted:
        try:
            with st.status("Executing multilingual AI ticket routing...", expanded=True) as status:
                st.write(f"• Applying '{nt_strategy}' dynamic routing strategy")
                st.write("• Detecting language and evaluating candidate models")
                result = service.create_ticket(
                    message,
                    similarity_threshold=sim_threshold,
                    translate_to_english=translate_opt,
                    language_override=nt_lang_override,
                    routing_strategy=nt_strategy,
                )
                st.write(
                    f"• Detected {result['analysis'].language_name} · Generated embedding & checked top-5 similar tickets"
                )
                st.write(f"• Stored Ticket #{result['ticket_id']} in SQLite")
                status.update(
                    label=f"Analysis complete ({result['analysis'].language_name}) — Routed to {result['analysis'].assigned_department}",
                    state="complete",
                    expanded=False,
                )
            st.session_state["new_ticket_last_result"] = result
            st.success(f"Ticket #{result['ticket_id']} analyzed and persisted.")
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Inference error: {exc}")

    last_res = st.session_state.get("new_ticket_last_result")
    if last_res:
        render_analysis_result(
            last_res["ticket_id"], last_res["analysis"], sla_info=last_res.get("sla")
        )
        render_audit_timeline_panel(
            service.get_ticket_audit_trail(last_res["ticket_id"]),
            ticket_id=last_res["ticket_id"],
            expanded=False,
        )
        kb_sol = last_res.get("kb_solutions")
        if kb_sol is not None:
            render_kb_solutions_panel(kb_sol, key_prefix=f"new_t_{last_res['ticket_id']}")
        created_ticket = service.get_ticket(last_res["ticket_id"])
        render_similar_tickets_panel(
            similar_tickets=last_res.get("similar_tickets", []),
            threshold=sim_threshold,
            key_prefix="new_ticket",
            service=service,
            current_ticket=created_ticket,
        )
        st.markdown('<div class="section-kicker">Execution Pipeline</div>', unsafe_allow_html=True)
        render_pipeline_flow(last_res["analysis"])
    else:
        render_html(
            """
            <div class="empty-state">
                <h4>Ready for live ticket analysis</h4>
                <p>Enter a customer message above and click <strong>Submit &amp; Analyze &rarr;</strong> to run DeBERTa and 3-class sentiment scoring.</p>
            </div>
            """
        )
