"""Reusable UI components and cached service accessor for Swapdel."""

import html
from typing import Any, Dict, List, Optional

import streamlit as st

from core.ticket_analyzer import TicketAnalysisResult
from services.ticket_service import TicketService

NAV_PAGES = [
    "Overview",
    "New Ticket",
    "Bulk Upload",
    "Ticket Queue",
    "Knowledge Base",
    "Model Registry",
    "Model Monitor",
    "Model Lab",
    "Model Playground",
]


@st.cache_resource
def get_ticket_service() -> TicketService:
    """Return a cached TicketService so loaded HF models persist across Streamlit reruns."""
    return TicketService()


def render_html(markup: str) -> None:
    """Render HTML cleanly without indentation or blank lines triggering Markdown code blocks."""
    compact = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def badge_html(text: str, tone: str = "gray") -> str:
    """Return an HTML pill badge with escaped text."""
    return f'<span class="pill pill-{tone}">{html.escape(str(text))}</span>'


def priority_tone(priority: str) -> str:
    """Map priority level to semantic pill tone."""
    return {"Critical": "critical", "High": "red", "Medium": "amber", "Low": "green"}.get(
        priority, "gray"
    )


def sla_tone(sla_status: str) -> str:
    """Map SLA state to semantic pill tone."""
    return {"Overdue": "red", "Approaching": "amber", "On Track": "blue", "Met": "green"}.get(
        sla_status, "gray"
    )


def escalation_tone(esc_status: str) -> str:
    """Map escalation status to semantic pill tone."""
    return {"Escalated": "critical", "Recommended": "amber", "None": "gray"}.get(
        esc_status, "gray"
    )


def sentiment_tone(sentiment: str) -> str:
    """Map sentiment label to semantic pill tone."""
    return {"POSITIVE": "green", "NEGATIVE": "red", "NEUTRAL": "gray"}.get(
        sentiment.upper(), "gray"
    )


def render_page_header(title: str, subtitle: str, eyebrow: Optional[str] = None) -> None:
    """Render a consistent header block across subpages."""
    eyebrow_html = (
        f'<div class="page-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    )
    render_html(
        f"""
        <div class="page-header">
            {eyebrow_html}
            <h1 class="page-title">{html.escape(title)}</h1>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """
    )


def render_metric_strip(items: List[Dict[str, str]]) -> None:
    """Render a single unified 4-cell metric strip without heavy dashboard cards."""
    cells_html = "".join(
        f'<div class="metric-cell">'
        f'<div class="saas-label">{html.escape(item["label"])}</div>'
        f'<div class="metric-num">{html.escape(item["value"])}</div>'
        f'<div class="saas-meta">{html.escape(item.get("meta", ""))}</div>'
        f"</div>"
        for item in items
    )
    render_html(f'<div class="metric-strip">{cells_html}</div>')


def render_section_header(title: str, note: str = "") -> None:
    """Render an Overview-style uppercase section heading with optional right-aligned note."""
    note_html = f'<span class="ui-section-note">{html.escape(note)}</span>' if note else ""
    render_html(
        f"""
        <div class="ui-section-head">
            <span class="ui-section-title">{html.escape(title)}</span>
            {note_html}
        </div>
        """
    )


def render_panel_header(title: str, subtitle: str = "") -> None:
    """Render a consistent title + subtitle header inside bordered cards or chart panels."""
    sub_html = f'<div class="ui-panel-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    render_html(
        f"""
        <div class="ui-panel-head">
            <div>
                <div class="ui-panel-title">{html.escape(title)}</div>
                {sub_html}
            </div>
        </div>
        """
    )


def render_kpi_grid(cards: List[Dict[str, str]], columns: int = 4) -> None:
    """Render balanced top-accent KPI cards matching the Overview telemetry grid."""
    mod_cls = {2: " ui-kpi-grid--2", 3: " ui-kpi-grid--3"}.get(columns, "")
    cards_html = "".join(
        f'<div class="ui-kpi-card {c.get("tone_cls", "")}">'
        f'<div class="ui-kpi-head"><span class="ui-kpi-label">{html.escape(c["label"])}</span>'
        f'{c.get("badge_html", "")}</div>'
        f'<div class="ui-kpi-value">{html.escape(c["value"])}</div>'
        f'<div class="ui-kpi-meta">{html.escape(c.get("meta", ""))}</div>'
        f"</div>"
        for c in cards
    )
    render_html(f'<div class="ui-kpi-grid{mod_cls}">{cards_html}</div>')


def render_empty_state(title: str, body: str, *, compact: bool = False) -> None:
    """Render a consistent light-mode empty state (full block or compact in-panel notice)."""
    if compact:
        render_html(
            f'<div class="ui-panel-empty"><strong>{html.escape(title)}</strong><div class="saas-meta">{html.escape(body)}</div></div>'
        )
        return
    render_html(
        f"""
        <div class="empty-state">
            <h4>{html.escape(title)}</h4>
            <p>{html.escape(body)}</p>
        </div>
        """
    )


def style_swapdel_chart(chart: Any, *, height: int = 220, right_pad: int = 14) -> Any:
    """Apply Swapdel's transparent light-mode Vega-Lite styling consistently across pages."""
    return (
        chart.properties(
            height=height,
            background="transparent",
            padding={"top": 6, "left": 4, "right": right_pad, "bottom": 4},
        )
        .configure_view(stroke=None)
    )


def render_routing_strategy_selector(service: TicketService, key_prefix: str) -> str:
    """Render synchronized routing strategy selector persisted across Streamlit pages."""
    strategies = list(service.get_routing_strategies())
    current = st.session_state.get("swapdel_routing_strategy", strategies[0])
    if current not in strategies:
        current = strategies[0]
    chosen = st.selectbox(
        "Routing Strategy",
        options=strategies,
        index=strategies.index(current),
        key=f"{key_prefix}_routing_strategy",
        help="Dynamically select models by Balanced default, Accuracy First, Speed First, or Resource Efficient.",
    )
    st.session_state["swapdel_routing_strategy"] = chosen
    return chosen


def _select_nav_page(page_name: str) -> None:
    """Update active page via button callback to avoid double-rerun lag."""
    st.session_state["active_page"] = page_name


def render_navigation(active_page: str) -> str:
    """Render the swapdel. wordmark, live model cache pill, and compact pill navigation."""
    service = get_ticket_service()
    models = service.get_registered_models()
    loaded_count = sum(1 for m in models if m["status"] == "Loaded")
    dot_class = "dot-ready" if loaded_count > 0 else "dot-idle"
    status_label = (
        f"{loaded_count}/{len(models)} Models Cached"
        if loaded_count > 0
        else "AI Router Ready"
    )

    render_html(
        f"""
        <div class="swapdel-topbar">
            <div class="swapdel-brand">
                <span class="swapdel-wordmark">swapdel<span class="swapdel-wordmark-dot">.</span></span>
                <span class="swapdel-tagline">Every customer message. Routed intelligently.</span>
            </div>
            <div class="swapdel-status-pill">
                <span class="status-dot {dot_class}"></span>
                <span>{html.escape(status_label)}</span>
            </div>
        </div>
        """
    )

    with st.container(key="nav_strip"):
        cols = st.columns(len(NAV_PAGES))
        for col, page_name in zip(cols, NAV_PAGES):
            btn_type = "primary" if page_name == active_page else "secondary"
            col.button(
                page_name,
                key=f"nav_{page_name}",
                type=btn_type,
                on_click=_select_nav_page,
                args=(page_name,),
            )

    return active_page


def render_pipeline_flow(analysis: Optional[TicketAnalysisResult] = None) -> None:
    """Render the connected multilingual processing pipeline."""
    stages = [
        (
            "01",
            "Customer Input & Lang",
            f"{analysis.language_name} ({analysis.detected_language})"
            if analysis
            else "EN / HI / MR detection",
        ),
        (
            "02",
            "AI Model Selection",
            f"{getattr(analysis, 'routing_strategy', 'Balanced')} · {analysis.detected_language.upper()}"
            if analysis
            else "Dynamic strategy & fallback",
        ),
        (
            "03",
            "Classification",
            f"{analysis.predicted_category} ({analysis.category_model_score:.2f})"
            if analysis
            else "6 categories + Uncertain",
        ),
        (
            "04",
            "Sentiment Analysis",
            f"{analysis.predicted_sentiment} ({analysis.sentiment_model_score:.2f})"
            if analysis
            else "Positive / Neutral / Negative",
        ),
        (
            "05",
            "Business Rules",
            f"{analysis.suggested_priority} · {analysis.human_review_status}"
            if analysis
            else "Urgency & review flags",
        ),
        (
            "06",
            "Department Assignment",
            analysis.assigned_department if analysis else "Final team routing",
        ),
    ]

    active_cls = "pipeline-node is-active" if analysis else "pipeline-node"
    parts: List[str] = []
    for idx, (num, title, detail) in enumerate(stages):
        parts.append(
            f"""
            <div class="{active_cls}">
                <div class="pipeline-node-idx">{num}</div>
                <div class="pipeline-node-title">{html.escape(title)}</div>
                <div class="pipeline-node-detail">{html.escape(detail)}</div>
            </div>
            """
        )
        if idx < len(stages) - 1:
            parts.append('<div class="pipeline-arrow">&rarr;</div>')

    render_html(f'<div class="pipeline-track">{"".join(parts)}</div>')

    if analysis:
        trace_exp = st.expander(
            "Pipeline execution trace & timing details",
            expanded=False,
            key="pipeline_trace_exp",
            on_change="rerun",
        )
        if trace_exp.open:
            with trace_exp:
                trans_line = (
                    f"\n- **Translation (`{analysis.translation_model_id}`):** `{analysis.translation_inference_ms:.1f} ms` (optional English aid; original text preserved)"
                    if analysis.translation_model_id
                    else ""
                )
                st.markdown(
                    f"- **Language Detected:** `{analysis.language_name} ({analysis.detected_language})` — {analysis.language_note}\n"
                    f"- **Classifier (`{analysis.classifier_model_id}`):** "
                    f"`{analysis.predicted_category}` (model score `{analysis.category_model_score:.3f}`) "
                    f"· Init `{analysis.classifier_load_ms:.1f} ms` · Inference `{analysis.classifier_inference_ms:.1f} ms`\n"
                    f"- **Sentiment Model (`{analysis.sentiment_model_id}`):** "
                    f"`{analysis.predicted_sentiment}` (model score `{analysis.sentiment_model_score:.3f}`) "
                    f"· Init `{analysis.sentiment_load_ms:.1f} ms` · Inference `{analysis.sentiment_inference_ms:.1f} ms`"
                    f"{trans_line}\n"
                    f"- **Business Rules:** Priority `{analysis.suggested_priority}` ({analysis.priority_reason}) · "
                    f"Review `{analysis.human_review_status}` ({analysis.review_reason})"
                )


def render_analysis_result(
    ticket_id: int,
    analysis: TicketAnalysisResult,
    sla_info: Optional[Dict[str, Any]] = None,
) -> None:
    """Render clean, scannable result cards after live AI ticket analysis."""
    lang_pill = badge_html(f"{analysis.language_name} ({analysis.detected_language})", "gray")
    dept_pill = badge_html(analysis.assigned_department, "blue")
    prio_pill = badge_html(
        f"{analysis.suggested_priority} Priority", priority_tone(analysis.suggested_priority)
    )
    sent_pill = badge_html(
        f"{analysis.predicted_sentiment} ({analysis.sentiment_model_score:.3f})",
        sentiment_tone(analysis.predicted_sentiment),
    )
    review_tone = "amber" if analysis.human_review_status == "NEEDS_REVIEW" else "green"
    review_pill = badge_html(analysis.human_review_status, review_tone)

    sla_pill = ""
    sla_line = (
        f'<div class="saas-meta"><strong>Demo SLA Target:</strong> '
        f'{analysis.sla_target_hours:g}h response window (configurable demonstration default)</div>'
    )
    if sla_info:
        sla_pill = " " + badge_html(f"SLA: {sla_info['sla_status']}", sla_tone(sla_info["sla_status"]))
        esc_badge = (
            " " + badge_html(f"Escalation: {sla_info['escalation_status']}", escalation_tone(sla_info["escalation_status"]))
            if sla_info.get("escalation_status", "None") != "None"
            else ""
        )
        sla_pill = f"{sla_pill}{esc_badge}"
        sla_line = (
            f'<div class="saas-meta"><strong>SLA Tracking:</strong> '
            f'{sla_info["target_hours"]:g}h demo target · Deadline <code>{html.escape(sla_info["response_deadline"])} UTC</code> · '
            f'{html.escape(sla_info["time_remaining_label"])} · Escalation: {html.escape(sla_info["escalation_status"])}</div>'
        )

    evidence_text = (
        ", ".join(f'"{html.escape(e)}"' for e in analysis.urgency_evidence)
        if analysis.urgency_evidence
        else "None matched (sentiment excluded from priority)"
    )
    signals_text = (
        ", ".join(html.escape(s) for s in analysis.urgency_signals)
        if analysis.urgency_signals
        else "No urgency dimensions triggered"
    )
    prio_review_text = html.escape(
        analysis.priority_review_reason or "Standard deterministic priority rule applied"
    )

    translation_block = ""
    if analysis.translated_message:
        translation_block = (
            f'<div class="saas-meta ui-subcard">'
            f'<strong>English Translation (Agent Aid · {html.escape(analysis.translation_model_id)}):</strong> '
            f'{html.escape(analysis.translated_message)}</div>'
        )

    render_html(
        f"""
        <div class="saas-card">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:0.75rem;">
                <div>
                    <div class="saas-label">Ticket #{ticket_id} · Routing &amp; SLA Decision</div>
                    <div class="saas-value">{html.escape(analysis.predicted_category)} &rarr; {html.escape(analysis.assigned_department)}</div>
                    <div class="saas-meta"><strong>Original ({html.escape(analysis.language_name)}):</strong> {html.escape(analysis.message)}</div>
                    {translation_block}
                    <div class="saas-meta" style="margin-top:0.45rem;"><strong>Priority Reason:</strong> {html.escape(analysis.priority_reason)}</div>
                    <div class="saas-meta"><strong>Rule vs Model Basis:</strong> {html.escape(analysis.priority_basis)} &middot; {html.escape(analysis.priority_confidence_note)}</div>
                    <div class="saas-meta"><strong>Urgency Dimensions &amp; Evidence:</strong> {signals_text} &middot; Evidence: {evidence_text}</div>
                    <div class="saas-meta"><strong>Priority Review Check:</strong> {prio_review_text}</div>
                    <div class="saas-meta"><strong>Category Review Check:</strong> {html.escape(analysis.review_reason)}</div>
                    {sla_line}
                </div>
                <div style="display:flex; gap:0.4rem; flex-wrap:wrap; align-items:center;">
                    {lang_pill} {dept_pill} {prio_pill} {sent_pill} {review_pill}{sla_pill}
                </div>
            </div>
        </div>
        """
    )

    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        with st.container(border=True):
            st.markdown("**Classification & Sentiment Breakdown**")
            st.caption(
                f"Predicted category: **{analysis.predicted_category}** "
                f"(uncalibrated model score `{analysis.category_model_score:.3f}`)"
            )
            for label, score in analysis.all_category_scores:
                st.progress(min(max(score, 0.0), 1.0), text=f"{label} — {score:.3f}")

            pos_score = analysis.sentiment_scores.get("POSITIVE", 0.0)
            neu_score = analysis.sentiment_scores.get("NEUTRAL", 0.0)
            neg_score = analysis.sentiment_scores.get("NEGATIVE", 0.0)
            st.caption(
                f"**Sentiment (`{analysis.predicted_sentiment}`):** "
                f"Positive `{pos_score:.3f}` · Neutral `{neu_score:.3f}` · Negative `{neg_score:.3f}`"
            )

    with col_right:
        render_html(
            f"""
            <div class="saas-card">
                <div class="saas-label">Model Execution Telemetry</div>
                <div class="saas-value">{analysis.inference_time_ms:.1f} ms inference</div>
                <div class="saas-meta">Initialization time: <strong>{analysis.model_loading_time_ms:.1f} ms</strong></div>
                <hr class="saas-divider" />
                <div class="saas-meta">
                    <strong>Classifier:</strong> <code>{html.escape(analysis.classifier_model_id)}</code><br/>
                    Init: {analysis.classifier_load_ms:.1f} ms · Inference: {analysis.classifier_inference_ms:.1f} ms
                </div>
                <div class="saas-meta" style="margin-top:0.55rem;">
                    <strong>Sentiment:</strong> <code>{html.escape(analysis.sentiment_model_id)}</code><br/>
                    Init: {analysis.sentiment_load_ms:.1f} ms · Inference: {analysis.sentiment_inference_ms:.1f} ms
                </div>
            </div>
            """
        )

    if getattr(analysis, "routing_decisions", None):
        render_routing_decision_panel(analysis.routing_decisions)

    if getattr(analysis, "explainability", None):
        render_explainability_panel(
            analysis.explainability, key_prefix=f"analysis_{ticket_id}"
        )


def render_routing_decision_panel(routing_decisions: Dict[str, Any]) -> None:
    """Display selected models, alternative candidates, strategy, reasons, latency, and fallbacks."""
    rows: List[Dict[str, Any]] = []
    for role in ("classification", "sentiment", "translation"):
        dec = routing_decisions.get(role)
        if isinstance(dec, dict) and dec.get("selected_model_id"):
            rows.append(dec)
    if not rows:
        return

    render_section_header(
        "Dynamic Model Routing Summary",
        "Selected models, strategy rationale, latency, and fallback events",
    )
    cards: List[str] = []
    for dec in rows:
        task_lbl = str(dec.get("task") or "task")
        strat = str(dec.get("routing_strategy") or "Balanced")
        sel_id = str(dec.get("selected_model_id") or "")
        pref_id = str(dec.get("preferred_model_id") or sel_id)
        reason = str(dec.get("selection_reason") or "")
        lat_ms = float(dec.get("inference_time_ms") or 0.0)
        fb_triggered = bool(dec.get("fallback_triggered"))
        fb_events = dec.get("fallback_events") or []
        alts = dec.get("alternative_models") or []
        alt_str = ", ".join(str(a.get("model_id", "")) for a in alts) or "None"
        fb_badge = (
            badge_html("Fallback Executed", "amber")
            if fb_triggered
            else badge_html(f"Strategy: {strat}", "blue")
        )
        fb_line = ""
        if fb_events:
            fb_msgs = "; ".join(
                f"{e.get('from_model_id')} -> {e.get('error')}" for e in fb_events
            )
            fb_line = (
                f'<div class="saas-meta" style="color:var(--warn-fg);margin-top:0.35rem;">'
                f'<strong>Fallback Event:</strong> {html.escape(fb_msgs)} (preferred: <code>{html.escape(pref_id)}</code>)</div>'
            )

        cards.append(
            f'<div class="saas-card saas-card--compact">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;">'
            f'<div><span class="saas-label">{html.escape(task_lbl.upper())}</span>'
            f'<span style="font-weight:600;margin-left:0.4rem;"><code>{html.escape(sel_id)}</code></span></div>'
            f'<div style="display:flex;gap:0.35rem;flex-wrap:wrap;">{fb_badge}{badge_html(f"{lat_ms:.1f} ms", "gray")}</div>'
            f'</div>'
            f'<div class="saas-meta" style="margin-top:0.35rem;"><strong>Selection Reason:</strong> {html.escape(reason)}</div>'
            f'<div class="saas-meta"><strong>Alternatives Evaluated:</strong> <code>{html.escape(alt_str)}</code></div>'
            f'{fb_line}</div>'
        )
    render_html("".join(cards))


def _audit_event_tone(event_type: str) -> str:
    return {
        "ticket_created": "blue",
        "ai_prediction_recorded": "blue",
        "department_assigned": "green",
        "review_decision": "green",
        "human_correction": "amber",
        "department_changed": "amber",
        "priority_changed": "amber",
        "escalation_changed": "red",
        "status_changed": "gray",
        "response_recorded": "green",
        "duplicate_relation_updated": "gray",
        "explainability_generated": "blue",
    }.get(event_type, "gray")


def _format_audit_state_dict(state: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key, val in state.items():
        if val is None or val == "" or val == [] or val == {}:
            continue
        if isinstance(val, (dict, list)):
            continue
        parts.append(f"{key}={val}")
    return ", ".join(parts)


def render_explainability_panel(
    explainability: Optional[Dict[str, Any]], key_prefix: str = "expl"
) -> None:
    """Render model-native supporting text spans, scores, alternatives, and review logic."""
    if not explainability:
        return

    pred_cat = str(explainability.get("predicted_category") or "")
    explained_cat = str(explainability.get("explained_candidate_category") or pred_cat)
    cat_score = float(explainability.get("category_model_score") or 0.0)
    conf = explainability.get("confidence") or {}
    margin = float(conf.get("top2_margin") or 0.0)
    model_id = str(explainability.get("model_id") or "")
    attr_note = str(explainability.get("attribution_note") or "")
    attr_time = float(explainability.get("attribution_time_ms") or 0.0)
    supporting = explainability.get("supporting_spans") or []
    all_spans = explainability.get("all_span_attributions") or []
    alts = explainability.get("alternative_categories") or []
    rev_expl = explainability.get("review_explanation") or {}

    render_section_header(
        "AI Explainability & Human-Review Decision",
        "Model-native occlusion spans and threshold gate checks",
    )

    alt_badges = " ".join(
        badge_html(f"{item['category']}: {float(item['model_score']):.3f}", "gray")
        for item in alts[:5]
    )
    spans_html = ""
    if supporting:
        span_items = "".join(
            f'<div class="ui-subcard" style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;">'
            f'<span style="font-size:0.88rem;color:var(--text-primary);">&ldquo;{html.escape(str(sp["text"]))}&rdquo;</span>'
            f'<span class="pill pill-blue">score drop -{float(sp["score_drop"]):.3f} (without span: {float(sp["ablated_score"]):.3f})</span>'
            f'</div>'
            for sp in supporting
        )
        spans_html = f'<div style="margin-top:0.65rem;"><div class="saas-label">Supporting Text (Model-Native Occlusion)</div>{span_items}</div>'
    else:
        spans_html = (
            f'<div class="saas-meta ui-subcard">'
            f'{html.escape(attr_note or "No span attribution data recorded.")}</div>'
        )

    render_html(
        f"""
        <div class="saas-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div class="saas-label">Model Attribution &amp; Confidence</div>
                    <div style="font-weight:600;font-size:0.98rem;color:#0F172A;">
                        {html.escape(pred_cat)} (score {cat_score:.3f} · top-2 margin {margin:.3f})
                    </div>
                    <div class="saas-meta">Candidate measured: <strong>{html.escape(explained_cat)}</strong> &middot; Model: <code>{html.escape(model_id)}</code> &middot; Occlusion time: {attr_time:.1f} ms</div>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                    {badge_html("Leave-One-Span-Out Occlusion", "blue")}
                </div>
            </div>
            <div style="margin-top:0.55rem;">
                <span class="saas-meta"><strong>Alternative categories (uncalibrated):</strong></span>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-top:0.3rem;">{alt_badges or '<span class="saas-meta">None</span>'}</div>
            </div>
            {spans_html}
        </div>
        """
    )

    if supporting and attr_note:
        st.caption(attr_note)

    checks = rev_expl.get("checks") or []
    if checks:
        check_rows_html = "".join(
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;'
            f'padding:0.4rem 0;border-bottom:1px solid #F1F5F9;">'
            f'<div><strong style="font-size:0.86rem;color:#0F172A;">{html.escape(str(chk["rule"]))}:</strong> '
            f'<span class="saas-meta">{html.escape(str(chk["detail"]))}</span></div>'
            f'<div>{badge_html(str(chk["status"]), "amber" if "Flag" in str(chk["status"]) or "Review" in str(chk["status"]) else "green")}</div>'
            f'</div>'
            for chk in checks
        )
        decision = str(rev_expl.get("decision") or "")
        dec_tone = "amber" if decision == "NEEDS_REVIEW" else "green"
        render_html(
            f"""
            <div class="saas-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.4rem;">
                    <div class="saas-label">Human-Review Gate Explanation</div>
                    {badge_html(decision or "Evaluated", dec_tone)}
                </div>
                <div class="saas-meta" style="margin-bottom:0.45rem;">{html.escape(str(rev_expl.get("summary") or ""))}</div>
                {check_rows_html}
            </div>
            """
        )

    if all_spans:
        spans_exp = st.expander(
            "Inspect all measured occlusion spans",
            expanded=False,
            key=f"{key_prefix}_all_spans_exp",
            on_change="rerun",
        )
        if spans_exp.open:
            with spans_exp:
                lines = [
                    f"- `{sp['text']}` -> impact **{sp['impact']}** "
                    f"(drop `{float(sp['score_drop']):+.4f}`, ablated score `{float(sp['ablated_score']):.4f}`)"
                    for sp in all_spans
                ]
                st.markdown("\n".join(lines))


def render_audit_timeline_panel(
    audit_events: List[Dict[str, Any]],
    ticket_id: int,
    expanded: bool = False,
) -> None:
    """Render chronological append-only AI and human actions lazily inside a batched expander."""
    exp = st.expander(
        f"Ticket #{ticket_id} Activity & Audit Timeline ({len(audit_events)} chronological events)",
        expanded=expanded,
        key=f"audit_exp_{ticket_id}",
        on_change="rerun",
    )
    if not exp.open:
        return
    with exp:
        if not audit_events:
            st.caption("No historical audit events recorded yet for this ticket.")
            return

        cards: List[str] = []
        for idx, ev in enumerate(audit_events, start=1):
            ev_type = str(ev.get("event_type") or "event")
            actor = str(ev.get("actor") or "system")
            ts = str(ev.get("created_at") or "")
            summary = str(ev.get("summary") or "")
            prev_str = _format_audit_state_dict(ev.get("previous_state") or {})
            new_str = _format_audit_state_dict(ev.get("new_state") or {})
            diff_html = ""
            if prev_str or new_str:
                diff_html = (
                    f'<div class="saas-meta" style="margin-top:0.3rem;">'
                    + (f'<strong>Previous:</strong> <code>{html.escape(prev_str)}</code> &rarr; ' if prev_str else "")
                    + (f'<strong>Recorded:</strong> <code>{html.escape(new_str)}</code>' if new_str else "")
                    + "</div>"
                )
            cards.append(
                f'<div class="saas-card saas-card--compact">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;">'
                f'<div style="display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap;">'
                f'<span class="saas-label">#{idx}</span>'
                f'{badge_html(ev_type, _audit_event_tone(ev_type))}'
                f'{badge_html(f"Actor: {actor}", "gray")}'
                f'</div>'
                f'<span class="saas-meta"><code>{html.escape(ts)} UTC</code></span>'
                f'</div>'
                f'<div style="margin-top:0.35rem;font-size:0.9rem;color:var(--text-primary);">{html.escape(summary)}</div>'
                f'{diff_html}</div>'
            )
        render_html("".join(cards))


def render_similar_tickets_panel(
    similar_tickets: List[Dict[str, Any]],
    threshold: float,
    key_prefix: str,
    service: Optional[TicketService] = None,
    current_ticket: Optional[Dict[str, Any]] = None,
    rerun_scope: Optional[str] = None,
) -> None:
    """Render semantically similar tickets with human confirmation controls."""
    render_section_header(
        "Similar Tickets (Semantic Duplicate Check)",
        "Cosine similarity overlap only — no automatic merges",
    )

    if current_ticket:
        dup_status = current_ticket.get("duplicate_status") or "UNCHECKED"
        dup_target = current_ticket.get("duplicate_of_ticket_id")
        if dup_status == "CONFIRMED_DUPLICATE" and dup_target:
            render_html(
                f'<div class="saas-card saas-card--compact saas-card--amber">'
                f'<span class="pill pill-amber">Confirmed Related / Duplicate</span> '
                f'<span class="saas-meta" style="margin-left:0.5rem;">Linked by agent to <strong>Ticket #{int(dup_target)}</strong> (original ticket preserved).</span>'
                f'</div>'
            )
        elif dup_status == "NOT_DUPLICATE":
            render_html(
                '<div class="saas-card saas-card--compact saas-card--green">'
                '<span class="pill pill-green">Marked Distinct</span> '
                '<span class="saas-meta" style="margin-left:0.5rem;">Agent confirmed this ticket is not a duplicate.</span>'
                '</div>'
            )

    st.caption(
        f"Top {len(similar_tickets)} matches with cosine similarity >= {threshold:.2f}. "
        "Cosine similarity measures semantic overlap (not a calibrated probability); no tickets are merged or deleted automatically."
    )

    if not similar_tickets:
        render_empty_state(
            "No similar tickets detected",
            f"No existing tickets exceeded the cosine similarity threshold ({threshold:.2f}).",
            compact=True,
        )
        return

    for idx, match in enumerate(similar_tickets):
        tid = int(match["ticket_id"])
        sim = float(match["similarity_score"])
        status_tone = {"New": "blue", "In Progress": "amber", "Resolved": "green"}.get(
            match["ticket_status"], "gray"
        )
        render_html(
            f"""
            <div class="saas-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div style="display:flex; align-items:center; gap:0.45rem; flex-wrap:wrap;">
                        <strong>Ticket #{tid}</strong>
                        {badge_html(f"Similarity {sim:.3f}", "blue")}
                        {badge_html(match["category"], "gray")}
                        {badge_html(match["department"], "blue")}
                        {badge_html(match["ticket_status"], status_tone)}
                    </div>
                </div>
                <p style="margin:0.55rem 0 0 0; font-size:0.9rem; color:#334155; line-height:1.5;">
                    {html.escape(match["original_message"])}
                </p>
            </div>
            """
        )
        if service and current_ticket:
            cur_id = int(current_ticket["id"])
            c1, c2, _ = st.columns([1.2, 1.1, 3.7])
            if c1.button(
                f"Confirm Related (#{tid})",
                key=f"{key_prefix}_dup_yes_{cur_id}_{tid}_{idx}",
                type="secondary",
                width="stretch",
            ):
                service.confirm_duplicate_relation(cur_id, tid, "CONFIRMED_DUPLICATE")
                st.session_state.pop("_tq_panel_memo", None)
                st.session_state["queue_flash"] = (
                    f"Confirmed Ticket #{cur_id} is related/duplicate of Ticket #{tid} (original records preserved)."
                )
                if rerun_scope:
                    st.rerun(scope=rerun_scope)
                st.rerun()
            if c2.button(
                "Not Duplicate",
                key=f"{key_prefix}_dup_no_{cur_id}_{tid}_{idx}",
                type="secondary",
                width="stretch",
            ):
                service.confirm_duplicate_relation(cur_id, tid, "NOT_DUPLICATE")
                st.session_state.pop("_tq_panel_memo", None)
                st.session_state["queue_flash"] = (
                    f"Marked Ticket #{cur_id} as distinct from Ticket #{tid}."
                )
                if rerun_scope:
                    st.rerun(scope=rerun_scope)
                st.rerun()


def render_kb_solutions_panel(kb_result: Any, key_prefix: str) -> None:
    """Display top-3 Knowledge Base solutions and an optional grounded draft response."""
    render_section_header(
        "Knowledge Base Suggested Solutions",
        "Top 3 semantically retrieved excerpts — grounded drafts never auto-send",
    )

    matches = getattr(kb_result, "matches", []) or []

    if not matches:
        reason = getattr(kb_result, "insufficiency_reason", "") or "No relevant KB matches found."
        render_empty_state(
            "No reliable Knowledge Base solution found",
            reason,
            compact=True,
        )
        return

    cards = [
        f'<div class="saas-card">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.45rem;">'
        f'<div><strong>{html.escape(match["title"])}</strong>'
        f'<span class="saas-meta" style="margin-left:0.5rem;">Source: <code>{html.escape(match["source_filename"])}</code></span></div>'
        f'<div style="display:flex; gap:0.35rem; flex-wrap:wrap;">'
        f'{badge_html(match["category"], "blue" if match.get("category_match") else "gray")} '
        f'{badge_html("Similarity {:.3f}".format(float(match["similarity_score"])), "blue")}</div>'
        f'</div>'
        f'<p style="margin:0.55rem 0 0 0; font-size:0.9rem; color:var(--text-secondary); line-height:1.55;">'
        f'{html.escape(match["excerpt"])}</p></div>'
        for match in matches
    ]
    render_html("".join(cards))

    if getattr(kb_result, "sufficient_info", False):
        sources_html = " ".join(
            badge_html(src, "green") for src in getattr(kb_result, "supporting_sources", [])
        )
        render_html(
            f"""
            <div class="saas-card saas-card--compact saas-card--green">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span class="pill pill-green">Grounded Draft Response · Review Before Sending</span>
                    <div style="display:flex; gap:0.35rem; flex-wrap:wrap;">{sources_html}</div>
                </div>
            </div>
            """
        )
        st.text_area(
            "Draft Customer Response (Editable — Never Auto-Sent)",
            value=kb_result.draft_response,
            height=170,
            key=f"{key_prefix}_kb_draft",
        )
    else:
        st.warning(
            f"**Insufficient Grounded Information:** {kb_result.insufficiency_reason}"
        )
