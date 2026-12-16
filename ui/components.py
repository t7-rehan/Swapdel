"""Reusable UI components and cached service accessor for Swapdel."""

from typing import Optional

import streamlit as st

from core.ticket_analyzer import TicketAnalysisResult
from services.ticket_service import TicketService

NAV_PAGES = [
    "Overview",
    "New Ticket",
    "Ticket Queue",
    "Model Registry",
    "Model Monitor",
]


@st.cache_resource
def get_ticket_service() -> TicketService:
    """Return a cached TicketService so loaded HF models persist across Streamlit reruns."""
    return TicketService()


def badge_html(text: str, tone: str = "gray") -> str:
    """Return an HTML pill badge for status, priority, or department tags."""
    return f'<span class="pill pill-{tone}">{text}</span>'


def priority_tone(priority: str) -> str:
    """Map priority level to badge tone."""
    return {"High": "red", "Medium": "amber", "Low": "green"}.get(priority, "gray")


def sentiment_tone(sentiment: str) -> str:
    """Map sentiment label to badge tone."""
    return "green" if sentiment.upper() == "POSITIVE" else "red"


def render_navigation(active_page: str) -> str:
    """Render the custom Swapdel brand bar, status indicator, and horizontal navigation."""
    service = get_ticket_service()
    models = service.get_registered_models()
    loaded_count = sum(1 for m in models if m["status"] == "Loaded")
    dot_class = "dot-ready" if loaded_count > 0 else "dot-idle"
    status_label = (
        f"Models Cached ({loaded_count}/{len(models)})"
        if loaded_count > 0
        else "AI Router Ready (Lazy Load)"
    )

    st.markdown(
        f"""
        <div class="swapdel-topbar">
            <div class="swapdel-brand">
                <span class="swapdel-wordmark">Swapdel</span>
                <span class="swapdel-tagline">Every customer message. Routed intelligently.</span>
            </div>
            <div class="swapdel-status-pill">
                <span class="status-dot {dot_class}"></span>
                <span>{status_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(len(NAV_PAGES))
    for col, page_name in zip(cols, NAV_PAGES):
        btn_type = "primary" if page_name == active_page else "secondary"
        if col.button(page_name, key=f"nav_{page_name}", type=btn_type, width="stretch"):
            st.session_state["active_page"] = page_name
            st.rerun()

    st.write("")
    return active_page


def render_pipeline_flow(analysis: Optional[TicketAnalysisResult] = None) -> None:
    """Render the interactive 6-step processing pipeline visualization."""
    stages = [
        (
            "Step 1",
            "Customer Input",
            f"{len(analysis.message)} chars validated" if analysis else "Text validation & bounds",
        ),
        (
            "Step 2",
            "AI Model Router",
            "Dispatched 2 tasks" if analysis else "Selects task models",
        ),
        (
            "Step 3",
            "DeBERTa Classification",
            f"{analysis.predicted_category} ({analysis.category_model_score:.2f})"
            if analysis
            else "6 support categories",
        ),
        (
            "Step 4",
            "DistilBERT Sentiment",
            f"{analysis.predicted_sentiment} ({analysis.sentiment_model_score:.2f})"
            if analysis
            else "Positive / Negative score",
        ),
        (
            "Step 5",
            "Business Rules",
            f"{analysis.suggested_priority} · {analysis.human_review_status}"
            if analysis
            else "Priority & review flags",
        ),
        (
            "Step 6",
            "Department Assignment",
            analysis.assigned_department if analysis else "Target support team",
        ),
    ]

    cols = st.columns(6)
    active_cls = "pipeline-card pipeline-card-active" if analysis else "pipeline-card"
    for col, (num, title, sub) in zip(cols, stages):
        col.markdown(
            f"""
            <div class="{active_cls}">
                <div class="pipeline-step-num">{num}</div>
                <div class="pipeline-step-name">{title}</div>
                <div class="pipeline-step-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    selected_stage = st.radio(
        "Inspect pipeline stage",
        [s[1] for s in stages],
        horizontal=True,
        key="pipeline_stage_inspect",
        label_visibility="collapsed",
    )

    stage_notes = {
        "Customer Input": "Strips whitespace and enforces 5–2000 character bounds before inference.",
        "AI Model Router": "Maps classification and sentiment tasks to cached Hugging Face pipelines in ModelManager.",
        "DeBERTa Classification": (
            f"Model: MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33 · "
            f"Top category: {analysis.predicted_category} (model score {analysis.category_model_score:.3f}, {analysis.classifier_inference_ms:.1f} ms)."
            if analysis
            else "Uses MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33 across 6 support labels."
        ),
        "DistilBERT Sentiment": (
            f"Model: distilbert/distilbert-base-uncased-finetuned-sst-2-english · "
            f"Sentiment: {analysis.predicted_sentiment} (model score {analysis.sentiment_model_score:.3f}, {analysis.sentiment_inference_ms:.1f} ms)."
            if analysis
            else "Uses distilbert/distilbert-base-uncased-finetuned-sst-2-english for polarity scoring."
        ),
        "Business Rules": (
            f"Priority: {analysis.suggested_priority} ({analysis.priority_reason}) · "
            f"Review: {analysis.human_review_status} ({analysis.review_reason})."
            if analysis
            else "Applies configurable urgency rules (negative sentiment alone never forces High priority) and review thresholds."
        ),
        "Department Assignment": (
            f"Routed to {analysis.assigned_department}."
            if analysis
            else "Maps predicted category to Finance, Logistics, Technical Support, Returns Team, Account Support, or General Support."
        ),
    }
    st.caption(f"**{selected_stage}:** {stage_notes[selected_stage]}")


def render_analysis_result(ticket_id: int, analysis: TicketAnalysisResult) -> None:
    """Render structured result cards after live AI ticket analysis."""
    dept_pill = badge_html(analysis.assigned_department, "blue")
    prio_pill = badge_html(f"{analysis.suggested_priority} Priority", priority_tone(analysis.suggested_priority))
    sent_pill = badge_html(
        f"{analysis.predicted_sentiment} ({analysis.sentiment_model_score:.3f})",
        sentiment_tone(analysis.predicted_sentiment),
    )
    review_tone = "amber" if analysis.human_review_status == "NEEDS_REVIEW" else "green"
    review_pill = badge_html(analysis.human_review_status, review_tone)

    st.markdown(
        f"""
        <div class="saas-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <div class="saas-label">Ticket #{ticket_id} Routed</div>
                    <div class="saas-value">{analysis.predicted_category} &rarr; {analysis.assigned_department}</div>
                </div>
                <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
                    {dept_pill} {prio_pill} {sent_pill} {review_pill}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-label">Predicted Category</div>
                <div class="saas-value">{analysis.predicted_category}</div>
                <div class="saas-meta">Model score (uncalibrated): <strong>{analysis.category_model_score:.3f}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        pos_score = analysis.sentiment_scores.get("POSITIVE", 0.0)
        neg_score = analysis.sentiment_scores.get("NEGATIVE", 0.0)
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-label">Sentiment Analysis</div>
                <div class="saas-value">{analysis.predicted_sentiment} ({analysis.sentiment_model_score:.3f})</div>
                <div class="saas-meta">POS: {pos_score:.3f} · NEG: {neg_score:.3f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-label">Execution Telemetry</div>
                <div class="saas-value">{analysis.inference_time_ms:.1f} ms inference</div>
                <div class="saas-meta">Model init: {analysis.model_loading_time_ms:.1f} ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("##### Priority & Review Rationale")
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-meta"><strong>Priority ({analysis.suggested_priority}):</strong> {analysis.priority_reason}</div>
                <div class="saas-meta" style="margin-top:0.5rem;"><strong>Human Review ({analysis.human_review_status}):</strong> {analysis.review_reason}</div>
                <div class="saas-meta" style="margin-top:0.5rem;"><strong>Models:</strong> <code>{analysis.classifier_model_id}</code>, <code>{analysis.sentiment_model_id}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_right:
        st.markdown("##### Alternative Category Scores")
        with st.container(border=True):
            st.caption("Uncalibrated zero-shot model scores across candidate labels")
            for label, score in analysis.all_category_scores:
                st.progress(min(max(score, 0.0), 1.0), text=f"{label}: {score:.3f}")
