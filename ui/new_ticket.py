"""New Ticket page: focused ticket submission, live execution progress, and result layout."""

import streamlit as st

from config.settings import SIMILARITY_THRESHOLD
from ui.components import (
    get_ticket_service,
    render_analysis_result,
    render_audit_timeline_panel,
    render_empty_state,
    render_html,
    render_kb_solutions_panel,
    render_page_header,
    render_pipeline_flow,
    render_routing_strategy_selector,
    render_section_header,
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

        act_note, act_reset, act_submit = st.columns(
            [3.2, 0.85, 1.45], vertical_alignment="center"
        )
        with act_note:
            st.caption(
                "Runs language detection, zero-shot category classification, sentiment, SLA rules, KB search, and duplicate check."
            )
        act_reset.button("Reset", type="secondary", on_click=_reset_new_ticket, width="stretch")
        submitted = act_submit.button("Submit & Analyze →", type="primary", width="stretch")

        col_lang, col_strat, col_thresh, col_tr = st.columns(
            [1.05, 1.15, 1.35, 1.15], vertical_alignment="bottom"
        )
        nt_lang_choice = col_lang.selectbox(
            "Language",
            ["Auto-Detect", "en (English)", "hi (Hindi)", "mr (Marathi)"],
            index=0,
            key="new_ticket_lang_override",
        )
        nt_lang_override = None if nt_lang_choice == "Auto-Detect" else nt_lang_choice.split(" ")[0]
        with col_strat:
            nt_strategy = render_routing_strategy_selector(service, "new_ticket")
        sim_threshold = col_thresh.slider(
            "Duplicate similarity threshold",
            min_value=0.30,
            max_value=0.95,
            value=SIMILARITY_THRESHOLD,
            step=0.05,
            key="new_ticket_sim_threshold",
        )
        translate_opt = col_tr.checkbox(
            "Translate HI/MR → EN",
            value=True,
            key="new_ticket_translate",
            help="Generates an optional English translation for agents while keeping the original message intact.",
        )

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
        render_section_header(
            "Analysis & Routing Result",
            f"Ticket #{last_res['ticket_id']} · Persisted in SQLite",
        )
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
        render_section_header("Execution Pipeline", "6-stage multilingual routing & SLA trace")
        render_pipeline_flow(last_res["analysis"])
    else:
        render_empty_state(
            "Ready for live ticket analysis",
            "Enter a customer message above and click Submit & Analyze → to run DeBERTa classification, 3-class sentiment scoring, SLA rules, KB retrieval, and duplicate detection.",
        )
