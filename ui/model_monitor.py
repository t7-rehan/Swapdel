"""Model Monitor & Dynamic Routing Dashboard: live routing selections, fallbacks, and latency telemetry."""

import html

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
from ui.components import (
    badge_html,
    get_ticket_service,
    render_html,
    render_metric_strip,
    render_page_header,
    render_routing_strategy_selector,
)

MODEL_SHORT_LABELS = {
    CLASSIFIER_MODEL_ID: "DeBERTa Zero-Shot (EN)",
    SENTIMENT_MODEL_ID: "CardiffNLP RoBERTa (EN)",
    EMBEDDING_MODEL_ID: "MiniLM-L6-v2 Embeddings (EN)",
    MULTILINGUAL_CLASSIFIER_MODEL_ID: "mDeBERTa-v3 Multilingual (HI/MR)",
    MULTILINGUAL_EMBEDDING_MODEL_ID: "Multilingual MiniLM-L12 (EN/HI/MR)",
    TRANSLATION_MODEL_ID: "OPUS-MT Multilingual → EN",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": "DistilBERT SST-2 (Baseline)",
    "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli": "Multilingual MiniLMv2-L6 NLI",
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student": "DistilBERT Multilingual Sentiment",
}


def _render_routing_dashboard(service) -> None:
    """Render Model Routing Dashboard: live candidate planner, executed routing log, and fallbacks."""
    metrics = service.get_routing_dashboard_metrics()
    hw = metrics["hardware"]
    ram_txt = f"{hw['available_ram_mb']:.0f} MB free" if hw.get("available_ram_mb") else "RAM n/a"

    render_html(
        f"""
        <div class="saas-card" style="padding:0.9rem 1.2rem;margin-bottom:0.9rem;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div class="saas-label">Active Execution Hardware</div>
                    <div class="saas-meta">Target device: <strong>{html.escape(str(hw['preferred_device']).upper())}</strong> &middot; CUDA available: {'Yes' if hw['cuda_available'] else 'No'} &middot; {html.escape(ram_txt)}</div>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                    {badge_html(f"Device: {str(hw['preferred_device']).upper()}", "blue")}
                    {badge_html(ram_txt, "gray")}
                </div>
            </div>
        </div>
        """
    )

    avg_lat_str = f"{metrics['avg_latency_ms']:.1f} ms" if metrics["avg_latency_ms"] is not None else "—"
    render_metric_strip(
        [
            {
                "label": "Routed Model Calls",
                "value": str(metrics["total_routed"]),
                "meta": "Persisted dynamic selections",
            },
            {
                "label": "Fallback Events",
                "value": str(metrics["fallback_count"]),
                "meta": "Recovered primary errors",
            },
            {
                "label": "Avg Routed Latency",
                "value": avg_lat_str,
                "meta": "Measured execution duration",
            },
            {
                "label": "Top Strategy Used",
                "value": str(metrics["top_strategy"]),
                "meta": "Most frequent active policy",
            },
        ]
    )

    st.markdown('<div class="section-kicker">Interactive Routing Strategy Planner</div>', unsafe_allow_html=True)
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.0, 1.3])
        p_task = c1.selectbox(
            "Task",
            ["classification", "sentiment", "embedding", "translation"],
            key="monitor_route_task",
        )
        lang_opts = ["hi", "mr"] if p_task == "translation" else ["en", "hi", "mr"]
        p_lang = c2.selectbox("Language", lang_opts, key="monitor_route_lang")
        with c3:
            p_strategy = render_routing_strategy_selector(service, "monitor_preview")

        plan = service.preview_routing_plan(
            task=p_task, language_code=p_lang, routing_strategy=p_strategy
        )
        sel = plan["selected"]
        alts = plan["alternatives"]
        alt_names = ", ".join(c["model_id"] for c in alts) or "None"

        render_html(
            f"""
            <div class="saas-card" style="padding:0.85rem 1rem;margin:0.4rem 0 0.75rem 0;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                    <div>
                        <div class="saas-label">Selected Model ({html.escape(p_strategy)})</div>
                        <div style="font-weight:600;color:#0F172A;"><code>{html.escape(sel['model_id'])}</code> &middot; {html.escape(sel['display_name'])}</div>
                    </div>
                    {badge_html("Loaded" if sel["is_loaded"] else "Lazy-Load Ready", "green" if sel["is_loaded"] else "blue")}
                </div>
                <div class="saas-meta" style="margin-top:0.35rem;"><strong>Selection Reason:</strong> {html.escape(plan['selection_reason'])}</div>
                <div class="saas-meta"><strong>Alternative Models:</strong> <code>{html.escape(alt_names)}</code></div>
            </div>
            """
        )

        cand_rows = [
            {
                "Role": "Selected" if idx == 0 else f"Alternative #{idx}",
                "Model ID": c["model_id"],
                "Available": "Yes" if c["available"] else "No",
                "Cache": f"Loaded ({c['device']})" if c["is_loaded"] else "Unloaded",
                "Measured Acc": f"{c['measured_accuracy']:.4f}" if c["measured_accuracy"] is not None else "Not benchmarked",
                "Measured Macro F1": f"{c['measured_macro_f1']:.4f}" if c["measured_macro_f1"] is not None else "Not benchmarked",
                "Avg Latency (ms)": f"{c['effective_latency_ms']:.1f}" if c["effective_latency_ms"] is not None else "Not measured",
                "Weights (MB)": f"{c['estimated_memory_mb']:.1f}" if c["estimated_memory_mb"] is not None else "—",
                "Recent Fails": int(c["recent_failures"]),
                "Source": c["eval_source"],
            }
            for idx, c in enumerate(plan["ranked_candidates"])
        ]
        st.dataframe(pd.DataFrame(cand_rows), width="stretch", hide_index=True)

    events = metrics["events"]
    fallback_rows = metrics["fallback_rows"]

    st.markdown('<div class="section-kicker">Fallback Events Log</div>', unsafe_allow_html=True)
    if fallback_rows:
        fb_table = []
        for ev in fallback_rows:
            errs = "; ".join(
                f"{item.get('from_model_id')}: {item.get('error')}"
                for item in ev.get("fallback_events", [])
            )
            fb_table.append(
                {
                    "Event ID": ev["id"],
                    "Ticket ID": ev["ticket_id"],
                    "Task": ev["task"],
                    "Lang": ev["language_code"],
                    "Strategy": ev["routing_strategy"],
                    "Preferred Model": ev["preferred_model_id"],
                    "Fallback Used": ev["selected_model_id"],
                    "Failure Detail": errs or ev["selection_reason"],
                    "Latency (ms)": round(float(ev["inference_time_ms"]), 1),
                    "Timestamp": ev["created_at"],
                }
            )
        st.dataframe(pd.DataFrame(fb_table), width="stretch", hide_index=True)
    else:
        render_html(
            """
            <div class="empty-state" style="padding:1.15rem 1.25rem;">
                <h4>No fallback events recorded</h4>
                <p>Preferred models succeeded across logged requests. If a primary model fails, automatic fallbacks appear here.</p>
            </div>
            """
        )

    st.markdown('<div class="section-kicker">Executed Routing Decisions</div>', unsafe_allow_html=True)
    if events:
        hist_rows = []
        for ev in events:
            alt_ids = ", ".join(
                str(a.get("model_id", "")) for a in ev.get("alternative_models", [])
            ) or "None"
            hist_rows.append(
                {
                    "Event ID": ev["id"],
                    "Ticket ID": ev["ticket_id"],
                    "Task": ev["task"],
                    "Lang": ev["language_code"],
                    "Routing Strategy": ev["routing_strategy"],
                    "Selected Model": ev["selected_model_id"],
                    "Alternative Models": alt_ids,
                    "Selection Reason": ev["selection_reason"],
                    "Actual Latency (ms)": round(float(ev["inference_time_ms"]), 1),
                    "Fallback": "Yes" if ev["fallback_triggered"] else "No",
                    "Hardware": ev["hardware_device"],
                    "Timestamp": ev["created_at"],
                }
            )
        st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
    else:
        render_html(
            """
            <div class="empty-state">
                <h4>No routed ticket executions logged yet</h4>
                <p>Submit or analyze a ticket on <strong>Overview</strong> or <strong>New Ticket</strong> to inspect dynamic model selections and actual execution latencies.</p>
            </div>
            """
        )


def _render_inference_telemetry(service) -> None:
    """Render raw SQLite inference_events telemetry, charts, and execution logs."""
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


def render() -> None:
    """Render the Model Monitor page with Dynamic Routing Dashboard and Inference Telemetry."""
    service = get_ticket_service()

    render_page_header(
        "Model Monitor",
        "Inspect dynamic model routing selections, fallback events, real inference latency, and execution history.",
        eyebrow="Routing & Observability",
    )

    tab_routing, tab_inf = st.tabs(["Model Routing Dashboard", "Inference Telemetry & Logs"])
    with tab_routing:
        _render_routing_dashboard(service)
    with tab_inf:
        _render_inference_telemetry(service)
