"""New Ticket page with prominent input and 6-step pipeline visualizer."""

import streamlit as st

from src.models.router import PipelineResult, route_ticket

SAMPLE_MESSAGES = [
    "I was charged twice on my invoice this month and need a correction.",
    "My package has been stuck in transit for 6 days with no tracking updates.",
    "The dashboard crashes with error 500 whenever I export a CSV report.",
    "I'd like to return my order and get a refund to my original card.",
    "I'm locked out of my account and password reset emails aren't arriving.",
]


def _render_pipeline(res: PipelineResult) -> None:
    """Render the 6-step processing pipeline and final routing decision."""
    st.markdown("### Processing Pipeline")
    cols = st.columns(6)
    steps = [
        ("1. Input", f"{len(res.message)} chars", "Validated"),
        ("2. Router", "Orchestrated", f"{res.total_latency_ms:.0f} ms total"),
        ("3. DeBERTa", res.category, f"{res.category_confidence:.0%} ({res.classifier_latency_ms:.0f} ms)"),
        ("4. DistilBERT", res.sentiment, f"{res.sentiment_confidence:.0%} ({res.sentiment_latency_ms:.0f} ms)"),
        ("5. Rules", res.priority, "Review" if res.needs_human_review else "Auto-approved"),
        ("6. Department", res.department, f"Ticket #{res.ticket_id}"),
    ]
    for col, (title, value, meta) in zip(cols, steps):
        col.markdown(
            f"""
            <div class="swapdel-step">
                <div class="swapdel-step-title">{title}</div>
                <div class="swapdel-step-value">{value}</div>
                <div class="swapdel-step-meta">{meta}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    if res.needs_human_review:
        st.warning(f"**Human Review Flagged:** {res.review_reason}")

    with st.expander("View All Category Confidence Scores"):
        for label, score in res.all_scores:
            st.progress(min(max(score, 0.0), 1.0), text=f"{label}: {score:.1%}")


def render() -> None:
    """Render the New Ticket page."""
    st.markdown(
        """
        <div class="swapdel-hero">
            <h1>Route a Customer Message</h1>
            <p>Enter a support message below to run zero-shot classification, sentiment analysis, and business rules.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_cols = st.columns(len(SAMPLE_MESSAGES))
    for idx, (col, sample) in enumerate(zip(sample_cols, SAMPLE_MESSAGES)):
        if col.button(f"Sample {idx + 1}", use_container_width=True):
            st.session_state["ticket_input"] = sample

    message = st.text_area(
        "Customer Message",
        key="ticket_input",
        height=130,
        placeholder="Paste or type a customer support message here...",
        label_visibility="collapsed",
    )

    if st.button("Analyze & Route Ticket", type="primary"):
        try:
            with st.spinner("Running AI classification and routing pipeline..."):
                result = route_ticket(message)
            _render_pipeline(result)
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Inference error: {exc}")
