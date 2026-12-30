"""Model Monitor & Dynamic Routing Dashboard: live routing selections, fallbacks, and latency telemetry."""

import html
from typing import Tuple

import altair as alt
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
    render_empty_state,
    render_html,
    render_kpi_grid,
    render_page_header,
    render_panel_header,
    render_routing_strategy_selector,
    render_section_header,
    style_swapdel_chart,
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


@st.fragment
def _render_routing_planner_fragment(service) -> None:
    """Scoped fragment so planner changes avoid re-running full Monitor DB queries."""
    with st.container(border=True):
        render_panel_header(
            "Candidate Selection Preview",
            "Simulate which registered model runs under each strategy and language",
        )
        c1, c2, c3 = st.columns([1.2, 1.0, 1.3], vertical_alignment="bottom")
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
            <div class="saas-card saas-card--compact ui-subcard">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                    <div>
                        <div class="saas-label">Selected Model ({html.escape(p_strategy)})</div>
                        <div style="font-weight:600;color:var(--text-primary);"><code>{html.escape(sel['model_id'])}</code> &middot; {html.escape(sel['display_name'])}</div>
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


@st.cache_data(max_entries=16, show_spinner=False)
def _build_monitor_latency_chart_cached(
    rows: Tuple[Tuple[str, int, float, float, float], ...],
) -> alt.Chart:
    """Build and cache light-mode horizontal bar chart of average model inference latency."""
    perf = pd.DataFrame(
        [
            {
                "model": m,
                "requests": req,
                "avg_latency_ms": avg_lat,
                "max_latency_ms": max_lat,
                "avg_load_ms": avg_load,
            }
            for m, req, avg_lat, max_lat, avg_load in rows
        ]
    )
    sorted_models = perf.sort_values("avg_latency_ms", ascending=False)["model"].tolist()
    base = alt.Chart(perf)
    bars = base.mark_bar(height=18, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#2563EB").encode(
        y=alt.Y(
            "model:N",
            sort=sorted_models,
            title=None,
            axis=alt.Axis(labelLimit=145, labelColor="#334155", labelFontSize=11, domain=False, ticks=False),
        ),
        x=alt.X(
            "avg_latency_ms:Q",
            title="Avg Latency (ms)",
            axis=alt.Axis(gridColor="#F1F5F9", domainColor="#E2E8F0", labelColor="#64748B", titleColor="#64748B", titleFontSize=11),
        ),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("requests:Q", title="Requests", format="d"),
            alt.Tooltip("avg_latency_ms:Q", title="Avg (ms)", format=".1f"),
            alt.Tooltip("max_latency_ms:Q", title="Max (ms)", format=".1f"),
            alt.Tooltip("avg_load_ms:Q", title="Avg Load (ms)", format=".1f"),
        ],
    )
    labels = base.mark_text(align="left", baseline="middle", dx=6, fontSize=11, color="#475569").encode(
        y=alt.Y("model:N", sort=sorted_models),
        x=alt.X("avg_latency_ms:Q"),
        text=alt.Text("avg_latency_ms:Q", format=".1f"),
    )
    return style_swapdel_chart(bars + labels, height=220, right_pad=28)


def _build_monitor_latency_chart(perf: pd.DataFrame) -> alt.Chart:
    key_rows = tuple(
        (
            str(r["model"]),
            int(r["requests"]),
            float(r["avg_latency_ms"]),
            float(r["max_latency_ms"]),
            float(r["avg_load_ms"]),
        )
        for _, r in perf.iterrows()
    )
    return _build_monitor_latency_chart_cached(key_rows)


@st.fragment
def _render_routing_events_table_fragment(events: list) -> None:
    """Paginate large routing decision logs (25 rows/page) inside a fragment."""
    total = len(events)
    page_size = 25
    if total > page_size:
        total_pages = (total + page_size - 1) // page_size
        page = min(max(1, int(st.session_state.get("mon_route_page", 1))), total_pages)
        c_info, c_prev, c_next = st.columns([2.6, 0.8, 0.8], vertical_alignment="center")
        start = (page - 1) * page_size
        end = min(total, start + page_size)
        c_info.caption(f"Showing decisions {start + 1}–{end} of {total} · Page {page}/{total_pages}")
        c_prev.button(
            "← Prev",
            key="mon_route_prev",
            disabled=(page <= 1),
            on_click=lambda: st.session_state.__setitem__("mon_route_page", page - 1),
            width="stretch",
        )
        c_next.button(
            "Next →",
            key="mon_route_next",
            disabled=(page >= total_pages),
            on_click=lambda: st.session_state.__setitem__("mon_route_page", page + 1),
            width="stretch",
        )
        page_events = events[start:end]
    else:
        page_events = events

    hist_rows = []
    for ev in page_events:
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


@st.fragment
def _render_inference_history_table_fragment(events: list) -> None:
    """Paginate large inference execution logs (25 rows/page) before formatting DataFrames."""
    total = len(events)
    page_size = 25
    if total > page_size:
        total_pages = (total + page_size - 1) // page_size
        page = min(max(1, int(st.session_state.get("mon_inf_page", 1))), total_pages)
        c_info, c_prev, c_next = st.columns([2.6, 0.8, 0.8], vertical_alignment="center")
        start = (page - 1) * page_size
        end = min(total, start + page_size)
        c_info.caption(f"Showing events {start + 1}–{end} of {total} · Page {page}/{total_pages}")
        c_prev.button(
            "← Prev",
            key="mon_inf_prev",
            disabled=(page <= 1),
            on_click=lambda: st.session_state.__setitem__("mon_inf_page", page - 1),
            width="stretch",
        )
        c_next.button(
            "Next →",
            key="mon_inf_next",
            disabled=(page >= total_pages),
            on_click=lambda: st.session_state.__setitem__("mon_inf_page", page + 1),
            width="stretch",
        )
        page_events = events[start:end]
    else:
        page_events = events

    df = pd.DataFrame(page_events)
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


def _render_routing_dashboard(service) -> None:
    """Render Model Routing Dashboard: live candidate planner, executed routing log, and fallbacks."""
    metrics = service.get_routing_dashboard_metrics()
    hw = metrics["hardware"]
    ram_txt = f"{hw['available_ram_mb']:.0f} MB free" if hw.get("available_ram_mb") else "RAM n/a"

    render_html(
        f"""
        <div class="saas-card saas-card--compact">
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
    render_section_header("Routing Telemetry", "Dynamic selection counts, fallbacks, and runtime latency")
    render_kpi_grid(
        [
            {
                "label": "Routed Calls",
                "value": str(metrics["total_routed"]),
                "meta": "Persisted dynamic selections",
                "tone_cls": "is-accent",
            },
            {
                "label": "Fallback Events",
                "value": str(metrics["fallback_count"]),
                "meta": "Recovered primary errors",
                "tone_cls": "is-warn" if metrics["fallback_count"] > 0 else "is-ok",
            },
            {
                "label": "Avg Routed Latency",
                "value": avg_lat_str,
                "meta": "Measured execution duration",
                "tone_cls": "is-accent",
            },
            {
                "label": "Top Strategy Used",
                "value": str(metrics["top_strategy"]),
                "meta": "Most frequent active policy",
                "tone_cls": "is-accent",
            },
        ]
    )

    render_section_header("Interactive Routing Strategy Planner", "Live strategy inspection against active registry")
    _render_routing_planner_fragment(service)

    events = metrics["events"]
    fallback_rows = metrics["fallback_rows"]

    render_section_header("Fallback Events Log", "Recorded primary-model failovers")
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
        render_empty_state(
            "No fallback events recorded",
            "Preferred models succeeded across logged requests. Automatic fallbacks appear here if a primary model fails.",
            compact=True,
        )

    render_section_header("Executed Routing Decisions", f"Latest {len(events)} recorded ticket routings")
    if events:
        _render_routing_events_table_fragment(events)
    else:
        render_empty_state(
            "No routed ticket executions logged yet",
            "Submit or analyze a ticket on Overview or New Ticket to inspect dynamic model selections and actual latencies.",
        )


def _render_inference_telemetry(service) -> None:
    """Render SQL-aggregated inference telemetry, charts, and bounded execution logs."""
    stats = service.get_inference_event_stats()
    total_success = stats["total_success"]
    total_failed = stats["total_failed"]
    if total_success == 0 and total_failed == 0:
        render_empty_state(
            "No inference logs recorded yet",
            "Analyze a customer ticket on Overview or New Ticket to populate real latency and execution telemetry.",
        )
        return

    avg_inf = f"{stats['avg_inference_ms']:.1f} ms" if stats["avg_inference_ms"] is not None else "—"
    avg_load = (
        f"{stats['avg_cold_load_ms']:.1f} ms"
        if stats["avg_cold_load_ms"] is not None
        else "0.0 ms (Cached)"
    )

    render_section_header("Execution Summary", "Aggregated directly from SQLite inference logs")
    render_kpi_grid(
        [
            {
                "label": "Successful Requests",
                "value": str(total_success),
                "meta": "Completed model calls",
                "tone_cls": "is-ok",
            },
            {
                "label": "Failed Requests",
                "value": str(total_failed),
                "meta": "Logged runtime/hub errors",
                "tone_cls": "is-danger" if total_failed > 0 else "is-ok",
            },
            {
                "label": "Avg. Inference Latency",
                "value": avg_inf,
                "meta": "Across successful calls",
                "tone_cls": "is-accent",
            },
            {
                "label": "Avg. Model Load Time",
                "value": avg_load,
                "meta": "Cold-start initialization",
                "tone_cls": "is-accent",
            },
        ]
    )

    if stats["per_model"]:
        render_section_header("Per-Model Performance Breakdown", "Latency distribution and request volume")
        col_l, col_r = st.columns([1.2, 1], gap="medium")
        perf = pd.DataFrame(stats["per_model"])
        perf["model"] = perf["model_id"].map(lambda m: MODEL_SHORT_LABELS.get(m, m))
        perf["avg_latency_ms"] = perf["avg_latency_ms"].round(1)
        perf["max_latency_ms"] = perf["max_latency_ms"].round(1)
        perf["avg_load_ms"] = perf["avg_load_ms"].round(1)
        with col_l:
            with st.container(border=True):
                render_panel_header(
                    "Individual Model Performance",
                    "Request counts, mean/peak execution speed, and load timing",
                )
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
                st.dataframe(perf_view, width="stretch", hide_index=True, height=220)

        with col_r:
            with st.container(border=True):
                render_panel_header(
                    "Average Inference Latency (ms)",
                    "Measured mean runtime execution time per model",
                )
                st.altair_chart(_build_monitor_latency_chart(perf), width="stretch", theme=None)

    events = service.list_inference_events(limit=250)
    render_section_header("Recent Execution History", f"Latest {len(events)} recorded inference events")
    _render_inference_history_table_fragment(events)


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
