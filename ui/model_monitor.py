"""Model Monitor page: actual inference telemetry, latency, success/failure counts, and history."""

import pandas as pd
import streamlit as st

from ui.components import get_ticket_service


def render() -> None:
    """Render the Model Monitor dashboard from actual SQLite inference_events logs."""
    service = get_ticket_service()

    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h2 style="margin-bottom:0.25rem;">Model Monitor</h2>
            <p style="color:#6B7280; margin:0;">Live inference telemetry, model loading times, and execution history from SQLite logs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    events = service.list_inference_events()
    if not events:
        st.markdown(
            """
            <div class="empty-state">
                <h4>No inference logs recorded yet</h4>
                <p>Analyze a customer ticket on <strong>Overview</strong> or <strong>New Ticket</strong> to populate real latency and execution metrics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(events)
    success_df = df[df["status"] == "SUCCESS"]
    failed_df = df[df["status"] == "FAILED"]

    total_success = len(success_df)
    total_failed = len(failed_df)
    avg_inf = f"{success_df['inference_time_ms'].mean():.1f} ms" if total_success else "—"
    non_zero_loads = success_df[success_df["model_loading_time_ms"] > 0]["model_loading_time_ms"]
    avg_load = f"{non_zero_loads.mean():.1f} ms" if not non_zero_loads.empty else "0.0 ms (Cached)"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Successful Inferences", total_success)
    c2.metric("Failed Inferences", total_failed)
    c3.metric("Avg. Inference Latency", avg_inf)
    c4.metric("Avg. Model Load Time", avg_load)

    if not success_df.empty:
        st.write("")
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("##### Individual Model Performance")
            perf = (
                success_df.groupby("model_id", as_index=False)
                .agg(
                    requests=("id", "count"),
                    avg_latency_ms=("inference_time_ms", "mean"),
                    max_latency_ms=("inference_time_ms", "max"),
                    avg_load_ms=("model_loading_time_ms", "mean"),
                )
            )
            perf["avg_latency_ms"] = perf["avg_latency_ms"].round(1)
            perf["max_latency_ms"] = perf["max_latency_ms"].round(1)
            perf["avg_load_ms"] = perf["avg_load_ms"].round(1)
            st.dataframe(perf, width="stretch", hide_index=True)

        with col_r:
            st.markdown("##### Average Latency by Model (ms)")
            chart_df = success_df.groupby("model_id")["inference_time_ms"].mean()
            st.bar_chart(chart_df)

    st.write("")
    st.markdown("##### Model Execution History")
    hist_cols = [
        "id",
        "ticket_id",
        "model_id",
        "task",
        "status",
        "inference_time_ms",
        "model_loading_time_ms",
        "error_message",
        "created_at",
    ]
    hist_df = df[hist_cols].copy()
    hist_df["inference_time_ms"] = hist_df["inference_time_ms"].round(1)
    hist_df["model_loading_time_ms"] = hist_df["model_loading_time_ms"].round(1)
    st.dataframe(hist_df, width="stretch", hide_index=True)
