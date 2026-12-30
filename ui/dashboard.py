"""Overview page: centerpiece AI prompt composer, connected pipeline, and HITL analytics."""

import html
from typing import Any, Dict, List, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from ui.components import (
    badge_html,
    get_ticket_service,
    render_analysis_result,
    render_audit_timeline_panel,
    render_html,
    render_pipeline_flow,
    render_routing_strategy_selector,
    style_swapdel_chart,
)

SAMPLE_MESSAGES = [
    ("EN · Double charge", "My payment was deducted twice for the same order."),
    ("HI · Billing", "मेरे ऑर्डर के लिए पैसे दो बार काट लिए गए हैं, कृपया जांच करें।"),
    ("MR · Delivery", "डिलिव्हरीची तारीख निघून गेली तरी माझे पार्सल अजून आलेले नाही."),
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


def _render_section_head(title: str, note: str = "") -> None:
    """Render an aligned Overview section heading with optional contextual metadata."""
    note_html = f'<span class="ov-section-note">{html.escape(note)}</span>' if note else ""
    render_html(
        f"""
        <div class="ov-section-head">
            <span class="ov-section-title">{html.escape(title)}</span>
            {note_html}
        </div>
        """
    )


def _render_panel_head(title: str, subtitle: str) -> None:
    """Render a consistent title + subtitle header inside an Overview chart or table card."""
    render_html(
        f"""
        <div class="ov-panel-head">
            <div>
                <div class="ov-panel-title">{html.escape(title)}</div>
                <div class="ov-panel-sub">{html.escape(subtitle)}</div>
            </div>
        </div>
        """
    )


def _render_kpi_grid(
    sla_metrics: Dict[str, Any],
    sla_targets: Dict[str, float],
    analytics: Dict[str, Any],
) -> None:
    """Render the 4 primary KPI cards above a compact 4-cell secondary telemetry strip."""
    crit_open = int(sla_metrics["critical_open_count"])
    overdue_open = int(sla_metrics["overdue_open_count"])
    needs_review = int(analytics["needs_review_count"])

    primary_cards = [
        {
            "label": "Total Tickets",
            "value": str(analytics["total_tickets"]),
            "meta": f"{sla_metrics['awaiting_response_count']} awaiting response · {sla_metrics['escalated_count']} escalated",
            "tone_cls": "is-accent",
            "badge": badge_html("SQLite Live", "gray"),
        },
        {
            "label": "Critical Open",
            "value": str(crit_open),
            "meta": f"{sla_metrics['critical_count']} total · {sla_targets['Critical']:g}h demo target",
            "tone_cls": "is-danger" if crit_open > 0 else "is-ok",
            "badge": badge_html("Urgent", "red") if crit_open > 0 else badge_html("Clear", "green"),
        },
        {
            "label": "Overdue SLA",
            "value": str(overdue_open),
            "meta": f"{sla_metrics['overdue_count']} total breached · {sla_metrics['approaching_count']} approaching",
            "tone_cls": "is-danger" if overdue_open > 0 else "is-ok",
            "badge": badge_html("Breached", "red") if overdue_open > 0 else badge_html("On Track", "green"),
        },
        {
            "label": "Needs Review",
            "value": str(needs_review),
            "meta": f"{analytics['auto_approved_count']} AI-approved · {analytics['reviewed_count']} reviewed",
            "tone_cls": "is-warn" if needs_review > 0 else "is-ok",
            "badge": badge_html("HITL Queue", "amber") if needs_review > 0 else badge_html("Cleared", "green"),
        },
    ]

    cards_html = "".join(
        f'<div class="ov-kpi-card {c["tone_cls"]}">'
        f'<div class="ov-kpi-head"><span class="ov-kpi-label">{html.escape(c["label"])}</span>{c["badge"]}</div>'
        f'<div class="ov-kpi-value">{html.escape(c["value"])}</div>'
        f'<div class="ov-kpi-meta">{html.escape(c["meta"])}</div>'
        f"</div>"
        for c in primary_cards
    )
    render_html(f'<div class="ov-kpi-grid">{cards_html}</div>')

    acc_pct_str = (
        f"{analytics['accepted_pct']:.1f}%"
        if analytics["accepted_pct"] is not None
        else "—"
    )
    corr_pct_str = (
        f" ({analytics['corrected_pct']:.1f}%)"
        if analytics["corrected_pct"] is not None
        else ""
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
    review_meta = (
        f"{analytics['accepted_count']} accepted · {analytics['corrected_count']} corrected{corr_pct_str}"
        if analytics["reviewed_count"] > 0
        else "No human reviews logged yet"
    )

    sub_cells = [
        ("SLA Approaching", str(sla_metrics["approaching_count"]), "Within 25% of deadline window"),
        ("Awaiting Response", str(sla_metrics["awaiting_response_count"]), f"{sla_metrics['escalated_count']} escalations active"),
        ("AI Acceptance Rate", acc_pct_str, review_meta),
        ("Avg AI Score (Acc / Corr)", f"{conf_acc_str} / {conf_corr_str}", "Accepted vs. corrected mean score"),
    ]
    sub_html = "".join(
        f'<div class="ov-subcell">'
        f'<div class="saas-label">{html.escape(label)}</div>'
        f'<div class="ov-subvalue">{html.escape(val)}</div>'
        f'<div class="saas-meta">{html.escape(meta)}</div>'
        f"</div>"
        for label, val, meta in sub_cells
    )
    render_html(f'<div class="ov-substrip">{sub_html}</div>')


@st.cache_data(max_entries=16, show_spinner=False)
def _build_department_sla_chart_cached(dept_rows: Tuple[Tuple[str, int, int, int, int, float], ...]) -> alt.Chart:
    """Build and cache light-mode horizontal stacked bar chart of department SLA health."""
    rows: List[Dict[str, Any]] = []
    dept_order = [
        r[0] for r in sorted(dept_rows, key=lambda x: x[1], reverse=True)
    ]
    status_defs = (
        ("On Track / Met", 0),
        ("Approaching", 1),
        ("Overdue", 2),
    )
    for dept_name, total, overdue, approaching, awaiting, on_time in dept_rows:
        on_track = max(0, total - overdue - approaching)
        counts = {
            "On Track / Met": on_track,
            "Approaching": approaching,
            "Overdue": overdue,
        }
        for status_name, order_idx in status_defs:
            rows.append(
                {
                    "Department": dept_name,
                    "SLA Status": status_name,
                    "StatusOrder": order_idx,
                    "Tickets": counts[status_name],
                    "Total Dept Tickets": total,
                    "Awaiting Response": awaiting,
                    "On-Time %": on_time,
                }
            )

    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(height=18, cornerRadius=2)
        .encode(
            y=alt.Y(
                "Department:N",
                sort=dept_order,
                title=None,
                axis=alt.Axis(labelLimit=130, labelColor="#334155", labelFontSize=12, domain=False, ticks=False),
            ),
            x=alt.X(
                "Tickets:Q",
                title="Tickets",
                axis=alt.Axis(
                    tickMinStep=1,
                    format="d",
                    gridColor="#F1F5F9",
                    domainColor="#E2E8F0",
                    labelColor="#64748B",
                    titleColor="#64748B",
                    titleFontSize=11,
                ),
            ),
            color=alt.Color(
                "SLA Status:N",
                scale=alt.Scale(
                    domain=["On Track / Met", "Approaching", "Overdue"],
                    range=["#2563EB", "#D97706", "#DC2626"],
                ),
                legend=alt.Legend(
                    orient="bottom",
                    direction="horizontal",
                    title=None,
                    symbolType="square",
                    labelColor="#475569",
                    labelFontSize=11,
                ),
            ),
            order=alt.Order("StatusOrder:Q", sort="ascending"),
            tooltip=[
                alt.Tooltip("Department:N"),
                alt.Tooltip("SLA Status:N"),
                alt.Tooltip("Tickets:Q", format="d"),
                alt.Tooltip("Total Dept Tickets:Q", title="Dept Total", format="d"),
                alt.Tooltip("Awaiting Response:Q", title="Awaiting", format="d"),
                alt.Tooltip("On-Time %:Q", title="On-Time %", format=".1f"),
            ],
        )
    )
    return style_swapdel_chart(chart, height=220, right_pad=14)


def _build_department_sla_chart(dept_perf: List[Dict[str, Any]]) -> alt.Chart:
    key_rows = tuple(
        (
            str(d["department"]),
            int(d["total_tickets"]),
            int(d["overdue_count"]),
            int(d["approaching_count"]),
            int(d["awaiting_response"]),
            float(d["sla_compliance_pct"]),
        )
        for d in dept_perf
    )
    return _build_department_sla_chart_cached(key_rows)


@st.cache_data(max_entries=16, show_spinner=False)
def _build_triage_outcomes_chart_cached(
    total: int,
    auto_approved: int,
    needs_review: int,
    accepted: int,
    corrected: int,
    other_reviewed: int,
) -> alt.Chart:
    """Build and cache light-mode horizontal bar chart of AI triage and HITL review states."""
    denom = max(1, total)
    entries = [
        ("AI-Approved", auto_approved),
        ("Needs Review", needs_review),
        ("Accepted", accepted),
        ("Corrected", corrected),
    ]
    domain = ["AI-Approved", "Needs Review", "Accepted", "Corrected"]
    palette = ["#2563EB", "#D97706", "#059669", "#0F172A"]
    if other_reviewed > 0:
        entries.append(("Reviewed (Other)", other_reviewed))
        domain.append("Reviewed (Other)")
        palette.append("#64748B")

    rows = [
        {
            "Outcome": label,
            "Tickets": count,
            "Share %": round(count / denom * 100.0, 1),
        }
        for label, count in entries
    ]
    df = pd.DataFrame(rows)
    base = alt.Chart(df)
    bars = base.mark_bar(height=18, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y(
            "Outcome:N",
            sort=domain,
            title=None,
            axis=alt.Axis(labelLimit=130, labelColor="#334155", labelFontSize=12, domain=False, ticks=False),
        ),
        x=alt.X(
            "Tickets:Q",
            title="Tickets",
            axis=alt.Axis(
                tickMinStep=1,
                format="d",
                gridColor="#F1F5F9",
                domainColor="#E2E8F0",
                labelColor="#64748B",
                titleColor="#64748B",
                titleFontSize=11,
            ),
        ),
        color=alt.Color(
            "Outcome:N",
            scale=alt.Scale(domain=domain, range=palette),
            legend=alt.Legend(
                orient="bottom",
                direction="horizontal",
                columns=5 if other_reviewed > 0 else 4,
                title=None,
                symbolType="square",
                labelColor="#475569",
                labelFontSize=11,
            ),
        ),
        tooltip=[
            alt.Tooltip("Outcome:N"),
            alt.Tooltip("Tickets:Q", format="d"),
            alt.Tooltip("Share %:Q", format=".1f"),
        ],
    )
    labels = base.mark_text(align="left", baseline="middle", dx=6, fontSize=11, color="#475569").encode(
        y=alt.Y("Outcome:N", sort=domain),
        x=alt.X("Tickets:Q"),
        text=alt.Text("Tickets:Q", format="d"),
    )
    return style_swapdel_chart(bars + labels, height=220, right_pad=22)


def _build_triage_outcomes_chart(analytics: Dict[str, Any]) -> alt.Chart:
    reviewed = int(analytics["reviewed_count"])
    accepted = int(analytics["accepted_count"])
    corrected = int(analytics["corrected_count"])
    return _build_triage_outcomes_chart_cached(
        int(analytics["total_tickets"]),
        int(analytics["auto_approved_count"]),
        int(analytics["needs_review_count"]),
        accepted,
        corrected,
        max(0, reviewed - accepted - corrected),
    )


@st.fragment
def _render_overview_triage_fragment(service) -> None:
    """Scoped fragment so sample chips, option toggles, and Clear skip rebuilding Overview charts."""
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

        left_act, right_clear, right_submit = st.columns(
            [3.3, 0.85, 1.45], vertical_alignment="center"
        )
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
        ov_opt1, ov_opt2, ov_opt3 = st.columns(
            [1.65, 1.05, 1.2], vertical_alignment="bottom"
        )
        translate_opt = ov_opt1.checkbox(
            "Translate HI/MR → EN (preserves original text)",
            value=False,
            key="overview_translate_opt",
        )
        lang_choice = ov_opt2.selectbox(
            "Language",
            ["Auto-Detect", "en (English)", "hi (Hindi)", "mr (Marathi)"],
            index=0,
            key="overview_lang_override",
        )
        with ov_opt3:
            routing_strategy = render_routing_strategy_selector(service, "overview")
        lang_override = None if lang_choice == "Auto-Detect" else lang_choice.split(" ")[0]
        st.caption("Example pills prefill sample text for testing without saving until you click Analyze Ticket.")

    if analyze_clicked:
        try:
            with st.status("Running Swapdel multilingual routing pipeline...", expanded=True) as status:
                st.write(f"1. Strategy '{routing_strategy}': detecting language & selecting AI models...")
                st.write("2. Running classification & sentiment analysis...")
                res = service.create_ticket(
                    message,
                    translate_to_english=translate_opt,
                    language_override=lang_override,
                    routing_strategy=routing_strategy,
                )
                st.write("3. Applying business rules and saving to SQLite...")
                status.update(
                    label=f"Ticket #{res['ticket_id']} ({res['analysis'].language_name}) routed to {res['analysis'].assigned_department}",
                    state="complete",
                    expanded=False,
                )
            st.session_state["overview_last_result"] = res
            st.rerun()
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Model execution failed: {exc}")

    last_res = st.session_state.get("overview_last_result")
    if last_res:
        render_analysis_result(
            last_res["ticket_id"], last_res["analysis"], sla_info=last_res.get("sla")
        )
        render_audit_timeline_panel(
            service.get_ticket_audit_trail(last_res["ticket_id"]),
            ticket_id=last_res["ticket_id"],
            expanded=False,
        )

    _render_section_head("Processing Pipeline", "6-stage multilingual routing & SLA flow")
    render_pipeline_flow(last_res["analysis"] if last_res else None)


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

    _render_overview_triage_fragment(service)

    ov_data = service.get_overview_dashboard_data()
    sla_metrics = ov_data["sla_metrics"]
    sla_targets = ov_data["sla_targets"]
    analytics = ov_data["review_analytics"]

    _render_section_head(
        "Workspace Telemetry",
        f"{sla_metrics['total_tickets']} tickets persisted · {sla_targets['Critical']:g}h Critical SLA demo target",
    )
    _render_kpi_grid(sla_metrics, sla_targets, analytics)

    q1, q2, q3 = st.columns(3)
    q1.button(
        "Critical & At-Risk SLA →",
        key="ov_open_at_risk_sla",
        type="secondary",
        on_click=_jump_to_queue,
        args=("Critical / SLA At-Risk",),
        width="stretch",
    )
    q2.button(
        "Needs Review Queue →",
        key="ov_open_needs_review",
        type="secondary",
        on_click=_jump_to_queue,
        args=("Needs Review",),
        width="stretch",
    )
    q3.button(
        "Inspect Corrected Tickets →",
        key="ov_open_corrected",
        type="secondary",
        on_click=_jump_to_queue,
        args=("Corrected",),
        width="stretch",
    )

    with st.expander("Configure Demonstration SLA Targets (Hours — Not Universal Standards)"):
        t1, t2, t3, t4, t5 = st.columns([1, 1, 1, 1, 1.15], vertical_alignment="bottom")
        crit_h = t1.number_input("Critical (h)", min_value=0.25, max_value=168.0, value=float(sla_targets["Critical"]), step=0.5, key="sla_cfg_crit")
        high_h = t2.number_input("High (h)", min_value=0.5, max_value=168.0, value=float(sla_targets["High"]), step=1.0, key="sla_cfg_high")
        med_h = t3.number_input("Medium (h)", min_value=1.0, max_value=336.0, value=float(sla_targets["Medium"]), step=2.0, key="sla_cfg_med")
        low_h = t4.number_input("Low (h)", min_value=1.0, max_value=720.0, value=float(sla_targets["Low"]), step=4.0, key="sla_cfg_low")
        if t5.button("Save SLA Targets", key="sla_cfg_save", type="primary", width="stretch"):
            service.update_sla_targets({"Critical": crit_h, "High": high_h, "Medium": med_h, "Low": low_h})
            st.rerun()

    if sla_metrics["total_tickets"] == 0:
        render_html(
            """
            <div class="empty-state">
                <h4>No ticket or review feedback data yet</h4>
                <p>Analyze a customer message above or process tickets to populate SLA health charts, team volume, and HITL review telemetry.</p>
            </div>
            """
        )
        return

    _render_section_head(
        "Distribution & Review Insights",
        "Live SQLite breakdown across routing teams and HITL outcomes",
    )
    with st.container(key="ov_charts_row"):
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            with st.container(border=True):
                _render_panel_head(
                    "Tickets & SLA Status by Department",
                    "Volume per support team segmented by live SLA health",
                )
                dept_perf = sla_metrics["department_performance"]
                if dept_perf:
                    st.altair_chart(
                        _build_department_sla_chart(dept_perf),
                        width="stretch",
                        theme=None,
                    )
                else:
                    render_html('<div class="ov-panel-empty">No department routing records available.</div>')

        with c_right:
            with st.container(border=True):
                _render_panel_head(
                    "AI Triage & Human Review Outcomes",
                    "Proportion of AI auto-approvals, pending reviews, and human overrides",
                )
                st.altair_chart(
                    _build_triage_outcomes_chart(analytics),
                    width="stretch",
                    theme=None,
                )

    render_html(
        '<div class="ov-footnote">Human corrections are saved in SQLite (<code>ticket_feedback</code>) strictly as evaluation data—models are never retrained automatically.</div>'
    )

    _render_section_head(
        "Operational Watchlist & Department SLA",
        "Priority queues requiring attention and team-level compliance",
    )
    with st.container(key="ov_details_row"):
        d_left, d_right = st.columns(2, gap="medium")
        with d_left:
            with st.container(border=True):
                _render_panel_head(
                    "At-Risk & Critical SLA Watchlist",
                    "Open critical, approaching, or breached tickets ordered by urgency",
                )
                if sla_metrics["at_risk_tickets"]:
                    risk_df = pd.DataFrame(sla_metrics["at_risk_tickets"])[
                        ["id", "priority", "department", "sla_status", "time_remaining_label", "escalation_status"]
                    ].rename(
                        columns={
                            "id": "ID",
                            "priority": "Priority",
                            "department": "Department",
                            "sla_status": "SLA",
                            "time_remaining_label": "Remaining",
                            "escalation_status": "Escalation",
                        }
                    )
                    st.dataframe(risk_df, width="stretch", hide_index=True, height=220)
                else:
                    render_html('<div class="ov-panel-empty">No open critical, approaching, or overdue tickets at this time.</div>')

        with d_right:
            with st.container(border=True):
                _render_panel_head(
                    "Most Corrected AI Categories",
                    "Original classifier categories most often updated by human reviewers",
                )
                if analytics["most_corrected_categories"]:
                    corr_df = pd.DataFrame(analytics["most_corrected_categories"]).rename(
                        columns={"category": "Original AI Category", "corrections": "Corrections"}
                    )
                    st.dataframe(corr_df, width="stretch", hide_index=True, height=220)
                else:
                    render_html('<div class="ov-panel-empty">No category corrections recorded yet.</div>')

    if sla_metrics["department_performance"]:
        with st.container(key="ov_dept_table"):
            with st.container(border=True):
                _render_panel_head(
                    "Department-Wise SLA Performance",
                    "Full response coverage, open critical/high load, and on-time compliance percentage",
                )
                dept_sla_df = pd.DataFrame(sla_metrics["department_performance"])[
                    [
                        "department",
                        "total_tickets",
                        "awaiting_response",
                        "critical_high_count",
                        "approaching_count",
                        "overdue_count",
                        "sla_compliance_pct",
                        "escalated_count",
                    ]
                ].rename(
                    columns={
                        "department": "Department",
                        "total_tickets": "Total",
                        "awaiting_response": "Awaiting",
                        "critical_high_count": "Crit/High",
                        "approaching_count": "Approaching",
                        "overdue_count": "Overdue",
                        "sla_compliance_pct": "On-Time %",
                        "escalated_count": "Escalated",
                    }
                )
                st.dataframe(
                    dept_sla_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "On-Time %": st.column_config.ProgressColumn(
                            "On-Time %",
                            format="%.1f%%",
                            min_value=0.0,
                            max_value=100.0,
                        )
                    },
                )
