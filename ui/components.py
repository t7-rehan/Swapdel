"""Reusable UI components and cached service accessor for Swapdel."""

import html
from typing import Any, Dict, List, Optional

import streamlit as st

from core.ticket_analyzer import TicketAnalysisResult
from services.ticket_service import TicketService

NAV_PAGES = [
    "Overview",
    "New Ticket",
    "Ticket Queue",
    "Model Registry",
    "Model Monitor",
    "Model Lab",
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
    return {"High": "red", "Medium": "amber", "Low": "green"}.get(priority, "gray")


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
            if col.button(page_name, key=f"nav_{page_name}", type=btn_type):
                st.session_state["active_page"] = page_name
                st.rerun()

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
            "Multilingual NLI"
            if (analysis and analysis.detected_language in ("hi", "mr"))
            else ("English Pipeline" if analysis else "Language-aware routing"),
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
        with st.expander("Pipeline execution trace & timing details"):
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


def render_analysis_result(ticket_id: int, analysis: TicketAnalysisResult) -> None:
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

    translation_block = ""
    if analysis.translated_message:
        translation_block = (
            f'<div class="saas-meta" style="margin-top:0.55rem; padding:0.6rem 0.75rem; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px;">'
            f'<strong>English Translation (Agent Aid · {html.escape(analysis.translation_model_id)}):</strong> '
            f'{html.escape(analysis.translated_message)}</div>'
        )

    render_html(
        f"""
        <div class="saas-card">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:0.75rem;">
                <div>
                    <div class="saas-label">Ticket #{ticket_id} · Routing Decision</div>
                    <div class="saas-value">{html.escape(analysis.predicted_category)} &rarr; {html.escape(analysis.assigned_department)}</div>
                    <div class="saas-meta"><strong>Original ({html.escape(analysis.language_name)}):</strong> {html.escape(analysis.message)}</div>
                    {translation_block}
                    <div class="saas-meta" style="margin-top:0.45rem;"><strong>Priority rule:</strong> {html.escape(analysis.priority_reason)}</div>
                    <div class="saas-meta"><strong>Review check:</strong> {html.escape(analysis.review_reason)}</div>
                </div>
                <div style="display:flex; gap:0.4rem; flex-wrap:wrap; align-items:center;">
                    {lang_pill} {dept_pill} {prio_pill} {sent_pill} {review_pill}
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
                <hr style="border:none; border-top:1px solid #E2E8F0; margin:0.85rem 0;" />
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


def render_similar_tickets_panel(
    similar_tickets: List[Dict[str, Any]],
    threshold: float,
    key_prefix: str,
    service: Optional[TicketService] = None,
    current_ticket: Optional[Dict[str, Any]] = None,
) -> None:
    """Render semantically similar tickets with human confirmation controls."""
    st.markdown('<div class="section-kicker">Similar Tickets (Semantic Duplicate Check)</div>', unsafe_allow_html=True)

    if current_ticket:
        dup_status = current_ticket.get("duplicate_status") or "UNCHECKED"
        dup_target = current_ticket.get("duplicate_of_ticket_id")
        if dup_status == "CONFIRMED_DUPLICATE" and dup_target:
            render_html(
                f'<div class="saas-card" style="padding:0.75rem 1.1rem; border-color:#FDE68A; background:#FFFBEB;">'
                f'<span class="pill pill-amber">Confirmed Related / Duplicate</span> '
                f'<span class="saas-meta" style="margin-left:0.5rem;">Linked by agent to <strong>Ticket #{int(dup_target)}</strong> (original ticket preserved).</span>'
                f'</div>'
            )
        elif dup_status == "NOT_DUPLICATE":
            render_html(
                '<div class="saas-card" style="padding:0.75rem 1.1rem;">'
                '<span class="pill pill-green">Marked Distinct</span> '
                '<span class="saas-meta" style="margin-left:0.5rem;">Agent confirmed this ticket is not a duplicate.</span>'
                '</div>'
            )

    st.caption(
        f"Top {len(similar_tickets)} matches with cosine similarity >= {threshold:.2f}. "
        "Cosine similarity measures semantic overlap (not a calibrated probability); no tickets are merged or deleted automatically."
    )

    if not similar_tickets:
        render_html(
            f"""
            <div class="empty-state" style="padding:1.5rem 1.25rem;">
                <h4>No similar tickets detected</h4>
                <p>No existing tickets exceeded the cosine similarity threshold ({threshold:.2f}).</p>
            </div>
            """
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
            <div class="saas-card" style="padding:1rem 1.25rem;">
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
                st.session_state["queue_flash"] = (
                    f"Confirmed Ticket #{cur_id} is related/duplicate of Ticket #{tid} (original records preserved)."
                )
                st.rerun()
            if c2.button(
                "Not Duplicate",
                key=f"{key_prefix}_dup_no_{cur_id}_{tid}_{idx}",
                type="secondary",
                width="stretch",
            ):
                service.confirm_duplicate_relation(cur_id, tid, "NOT_DUPLICATE")
                st.session_state["queue_flash"] = (
                    f"Marked Ticket #{cur_id} as distinct from Ticket #{tid}."
                )
                st.rerun()
