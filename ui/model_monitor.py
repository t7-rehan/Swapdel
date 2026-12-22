"""Model Monitor page: actual inference telemetry, latency breakdown, and execution logs."""

import pandas as pd
import streamlit as st

from config.settings import (
    CLASSIFIER_MODEL_ID,
    EMBEDDING_MODEL_ID,
    MULTILINGUAL_CLASSIFIER_MODEL_ID,
    MULTILINGUAL_EMBEDDING_MODEL_ID,
    SENTIMENT_MODEL_ID,
    TRANSLATION_MODEL_ID,
)
from ui.components import get_ticket_service, render_html, render_metric_strip, render_page_header

MODEL_SHORT_LABELS = {
    CLASSIFIER_MODEL_ID: "DeBERTa Zero-Shot (EN)",
    SENTIMENT_MODEL_ID: "CardiffNLP RoBERTa (EN)",
    EMBEDDING_MODEL_ID: "MiniLM-L6-v2 Embeddings (EN)",
    MULTILINGUAL_CLASSIFIER_MODEL_ID: "mDeBERTa-v3 Multilingual (HI/MR)",
    MULTILINGUAL_EMBEDDING_MODEL_ID: "Multilingual MiniLM-L12 (EN/HI/MR)",
    TRANSLATION_MODEL_ID: "OPUS-MT Multilingual → EN",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": "DistilBERT SST-2 (Baseline)",
}


def render() -> None:
    """Render the Model Monitor page from real SQLite inference_events logs."""
    service = get_ticket_service()

    render_page_header(
        "Model Monitor",
        "Real-time inference telemetry, model initialization times, and execution history from SQLite.",
        eyebrow="Observability",
    )

    events = service.list_inference_events()
    if not events:
        render_html(
            """
            <div class="empty-state">
                <h4>No inference logs recorded yet</h4>
                <p>Analyze a customer ticket on <strong>Overview</strong> or <strong>New Ticket</strong> to populate real latency and execution telemetry.</p>
            </div>
            """
        )
        return

    df = pd.DataFrame(events)
    success_df = df[df["status"] == "SUCCESS"]
    failed_df = df[df["status"] == "FAILED"]

    total_success = len(success_df)
    total_failed = len(failed_df)
    avg_inf = f"{success_df['inference_time_ms'].mean():.1f} ms" if total_success else "—"
    non_zero_loads = success_df[success_df["model_loading_time_ms"] > 0]["model_loading_time_ms"]
    avg_load = (
        f"{non_zero_loads.mean():.1f} ms" if not non_zero_loads.empty else "0.0 ms (Cached)"
    )

    render_metric_strip(
        [
            {
                "label": "Successful Requests",
                "value": str(total_success),
                "meta": "Completed model calls",
            },
            {
                "label": "Failed Requests",
                "value": str(total_failed),
                "meta": "Logged runtime/hub errors",
            },
            {
                "label": "Avg. Inference Latency",
                "value": avg_inf,
                "meta": "Across successful calls",
            },
            {
                "label": "Avg. Model Load Time",
                "value": avg_load,
                "meta": "Cold-start initialization",
            },
        ]
    )

    if not success_df.empty:
        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            st.markdown('<div class="section-kicker">Individual Model Performance</div>', unsafe_allow_html=True)
            perf = (
                success_df.groupby("model_id", as_index=False)
                .agg(
                    requests=("id", "count"),
                    avg_latency_ms=("inference_time_ms", "mean"),
                    max_latency_ms=("inference_time_ms", "max"),
                    avg_load_ms=("model_loading_time_ms", "mean"),
                )
            )
            perf["model"] = perf["model_id"].map(lambda m: MODEL_SHORT_LABELS.get(m, m))
            perf["avg_latency_ms"] = perf["avg_latency_ms"].round(1)
            perf["max_latency_ms"] = perf["max_latency_ms"].round(1)
            perf["avg_load_ms"] = perf["avg_load_ms"].round(1)
            perf_view = perf[
                ["model", "requests", "avg_latency_ms", "max_latency_ms", "avg_load_ms"]
            ].rename(
                columns={
                    "model": "Model",
                    "requests": "Requests",
                    "avg_latency_ms": "Avg Latency (ms)",
                    "max_latency_ms": "Max Latency (ms)",
                    "avg_load_ms": "Avg Load (ms)",
                }
            )
            st.dataframe(perf_view, width="stretch", hide_index=True)

        with col_r:
            st.markdown('<div class="section-kicker">Average Inference Latency (ms)</div>', unsafe_allow_html=True)
            chart_df = (
                success_df.assign(
                    model=success_df["model_id"].map(lambda m: MODEL_SHORT_LABELS.get(m, m))
                )
                .groupby("model")["inference_time_ms"]
                .mean()
            )
            st.bar_chart(chart_df)

    st.markdown('<div class="section-kicker">Execution History</div>', unsafe_allow_html=True)
    if "model_revision" not in df.columns:
        df["model_revision"] = ""
    if "config_hash" not in df.columns:
        df["config_hash"] = ""
    hist_df = df[
        [
            "id",
            "ticket_id",
            "model_id",
            "model_revision",
            "config_hash",
            "task",
            "status",
            "inference_time_ms",
            "model_loading_time_ms",
            "error_message",
            "created_at",
        ]
    ].rename(
        columns={
            "id": "Event ID",
            "ticket_id": "Ticket ID",
            "model_id": "Model ID",
            "model_revision": "Revision",
            "config_hash": "Config Hash",
            "task": "Task",
            "status": "Status",
            "inference_time_ms": "Inference (ms)",
            "model_loading_time_ms": "Load (ms)",
            "error_message": "Error",
            "created_at": "Timestamp",
        }
    )
    hist_df["Revision"] = hist_df["Revision"].map(lambda s: str(s)[:12] if s else "—")
    hist_df["Config Hash"] = hist_df["Config Hash"].map(lambda s: str(s)[:12] if s else "—")
    hist_df["Inference (ms)"] = hist_df["Inference (ms)"].round(1)
    hist_df["Load (ms)"] = hist_df["Load (ms)"].round(1)
    st.dataframe(hist_df, width="stretch", hide_index=True)
