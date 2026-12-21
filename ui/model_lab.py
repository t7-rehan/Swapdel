"""Model Lab page: compare pretrained Hugging Face models on held-out support tickets."""

import html

import pandas as pd
import streamlit as st

from core.model_manager import SUPPORTED_TASKS
from evaluation.dev_dataset import DEV_EVAL_DATASET
from evaluation.lab_dataset import LAB_EVAL_DATASET
from ui.components import (
    badge_html,
    get_ticket_service,
    render_html,
    render_metric_strip,
    render_page_header,
)

TASK_LABELS = {
    "sentiment-analysis": "Sentiment Analysis (POSITIVE / NEGATIVE / NEUTRAL)",
    "zero-shot-classification": "Zero-Shot Ticket Classification (7 Categories)",
}

DATASETS = {
    "Model Lab Held-Out Test Set (n=21)": LAB_EVAL_DATASET,
    "Phase 4 Development Eval Set (n=28)": DEV_EVAL_DATASET,
}


def render() -> None:
    """Render the Model Lab benchmarking and comparison workspace."""
    service = get_ticket_service()
    all_models = service.ensure_model_lab_presets()

    render_page_header(
        "Model Lab",
        "Benchmark and compare Hugging Face models side-by-side on held-out support tickets without affecting production routing.",
        eyebrow="Evaluation & Benchmarking",
    )

    if flash := st.session_state.pop("lab_flash", None):
        st.success(flash)

    render_html(
        """
        <div class="saas-card" style="padding:0.85rem 1.15rem; margin-bottom:1.1rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <span class="saas-meta" style="margin:0;">
                    <strong>Production Isolation:</strong> Experimental models added or tested in Model Lab never automatically replace Swapdel's production models.
                </span>
                <span class="pill pill-blue">Safe Sandbox</span>
            </div>
        </div>
        """
    )

    # --- Section 1: Task & Model Selection + Dynamic Registration ---
    col_cfg, col_add = st.columns([1.35, 1])
    with col_cfg:
        with st.container(border=True):
            st.markdown("**1. Select Compatible Models to Compare**")
            selected_task = st.selectbox(
                "Evaluation Task",
                list(SUPPORTED_TASKS),
                format_func=lambda t: TASK_LABELS.get(t, t),
                key="lab_task_select",
            )

            compatible = [m for m in all_models if m["task"] == selected_task]
            key_to_meta = {m["key"]: m for m in compatible}

            def _fmt_model(k: str) -> str:
                m = key_to_meta[k]
                tag = "Experimental" if m["is_experimental"] else "Production"
                return f"{m['display_name']} · {m['model_id']} [{tag}]"

            selected_keys = st.multiselect(
                "Compatible Models (select 2 or more)",
                options=list(key_to_meta.keys()),
                default=list(key_to_meta.keys())[:2],
                format_func=_fmt_model,
                key=f"lab_models_{selected_task}",
            )

            dataset_name = st.selectbox(
                "Evaluation Dataset",
                list(DATASETS.keys()),
                key="lab_dataset_select",
            )
            dataset = DATASETS[dataset_name]

            cuda_ready = service.is_cuda_available()
            c_dev, c_cold = st.columns(2)
            device_options = ["cpu", "cuda"] if cuda_ready else ["cpu"]
            device_pref = c_dev.selectbox(
                "Execution Device",
                device_options,
                help="CPU is the default. CUDA is shown when PyTorch detects an available GPU.",
                key="lab_device_pref",
            )
            measure_cold = c_cold.checkbox(
                "Measure Cold-Start Load",
                value=True,
                help="Unloads selected models before running so cold load and first-sample latency are measured accurately.",
                key="lab_measure_cold",
            )

    with col_add:
        with st.container(border=True):
            st.markdown("**Add Hugging Face Model ID**")
            new_model_id = st.text_input(
                "Hugging Face Model ID",
                placeholder="e.g. typeform/distilbert-base-uncased-mnli",
                key="lab_new_model_id",
            )
            new_task = st.selectbox(
                "Model Task Type",
                list(SUPPORTED_TASKS),
                format_func=lambda t: TASK_LABELS.get(t, t),
                key="lab_new_model_task",
            )
            validate_immediately = st.checkbox(
                "Download, validate & load on demand",
                value=True,
                key="lab_validate_now",
            )
            if st.button("Register Model for Lab", type="secondary", width="stretch"):
                try:
                    with st.spinner("Validating Hugging Face model compatibility..."):
                        reg = service.register_lab_model(
                            model_id=new_model_id,
                            task=new_task,
                            validate_now=validate_immediately,
                        )
                    st.session_state["lab_flash"] = (
                        f"Registered '{reg['model_id']}' ({reg['task']}) — status: {reg['status']}."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Model registration failed: {exc}")

    # --- Preview Held-Out Evaluation Dataset ---
    with st.expander(f"Inspect {dataset_name} ({len(dataset)} labeled samples)"):
        ds_df = pd.DataFrame(dataset)[
            ["id", "expected_category", "expected_sentiment", "traits", "text"]
        ].rename(
            columns={
                "id": "ID",
                "expected_category": "Expected Category",
                "expected_sentiment": "Expected Sentiment",
                "traits": "Traits",
                "text": "Customer Message",
            }
        )
        st.dataframe(ds_df, width="stretch", hide_index=True)

    # --- Run Comparison CTA ---
    run_disabled = len(selected_keys) < 2
    if run_disabled:
        st.info("Select at least two compatible models above to run a side-by-side comparison.")

    if st.button(
        "Run Model Comparison →",
        type="primary",
        disabled=run_disabled,
        width="stretch",
        key="lab_run_btn",
    ):
        try:
            with st.status(
                f"Benchmarking {len(selected_keys)} models on {len(dataset)} test tickets...",
                expanded=True,
            ) as status:
                output = service.run_model_lab_comparison(
                    model_keys=selected_keys,
                    dataset=dataset,
                    task=selected_task,
                    device_preference=device_pref,
                    measure_cold_start=measure_cold,
                    progress_callback=lambda msg: st.write(f"• {msg}"),
                )
                status.update(
                    label=f"Benchmark complete across {len(selected_keys)} models",
                    state="complete",
                    expanded=False,
                )
            st.session_state["lab_last_run"] = {
                "dataset_name": dataset_name,
                "task": selected_task,
                **output,
            }
        except Exception as exc:
            st.error(f"Benchmark failed: {exc}")

    # --- Section 2: Benchmark Results, Charts, Confusion Matrices & CSV Export ---
    last_run = st.session_state.get("lab_last_run")
    if not last_run:
        render_html(
            """
            <div class="empty-state">
                <h4>Ready to benchmark models</h4>
                <p>Select two or more models for a task above and click <strong>Run Model Comparison &rarr;</strong> to measure real latency, accuracy, F1, and confusion matrices.</p>
            </div>
            """
        )
        return

    results = last_run["results"]
    summary_df: pd.DataFrame = last_run["summary_df"]
    predictions_df: pd.DataFrame = last_run["predictions_df"]

    best_f1 = max(results, key=lambda r: r.macro_f1)
    fastest_warm = min(results, key=lambda r: r.warm_avg_latency_ms)

    st.markdown('<div class="section-kicker">Benchmark Highlights</div>', unsafe_allow_html=True)
    render_metric_strip(
        [
            {
                "label": "Best Macro F1",
                "value": f"{best_f1.macro_f1:.3f}",
                "meta": best_f1.display_name,
            },
            {
                "label": "Fastest Warm Latency",
                "value": f"{fastest_warm.warm_avg_latency_ms:.1f} ms",
                "meta": fastest_warm.display_name,
            },
            {
                "label": "Models Compared",
                "value": str(len(results)),
                "meta": last_run["task"],
            },
            {
                "label": "Test Samples",
                "value": str(len(results[0].predictions)),
                "meta": last_run["dataset_name"],
            },
        ]
    )

    st.markdown('<div class="section-kicker">Side-by-Side Comparison Table</div>', unsafe_allow_html=True)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    c_exp1, c_exp2, _ = st.columns([1.3, 1.4, 3.3])
    c_exp1.download_button(
        "Export Summary CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="swapdel_model_lab_summary.csv",
        mime="text/csv",
        width="stretch",
    )
    c_exp2.download_button(
        "Export Predictions CSV",
        data=predictions_df.to_csv(index=False).encode("utf-8"),
        file_name="swapdel_model_lab_predictions.csv",
        mime="text/csv",
        width="stretch",
    )

    chart_l, chart_r = st.columns(2)
    with chart_l:
        st.markdown('<div class="section-kicker">Accuracy & Macro F1</div>', unsafe_allow_html=True)
        score_chart = summary_df.set_index("Model")[["Accuracy", "Macro F1"]]
        st.bar_chart(score_chart)

    with chart_r:
        st.markdown('<div class="section-kicker">Latency Profile (ms)</div>', unsafe_allow_html=True)
        lat_chart = summary_df.set_index("Model")[["Cold 1st Inf (ms)", "Warm Avg Inf (ms)"]]
        st.bar_chart(lat_chart)

    st.markdown('<div class="section-kicker">Per-Model Confusion Matrix & Class Metrics</div>', unsafe_allow_html=True)
    tabs = st.tabs([r.display_name for r in results])
    for tab, res in zip(tabs, results):
        with tab:
            mem_str = (
                f"{res.weights_memory_mb:.1f} MB weights"
                if res.weights_memory_mb is not None
                else "Memory N/A"
            )
            render_html(
                f"""
                <div class="saas-card" style="padding:0.9rem 1.15rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <span><strong>{html.escape(res.model_id)}</strong> &middot; {badge_html(res.device_used, 'blue')}</span>
                        <span class="saas-meta" style="margin:0;">Cold load: <strong>{res.cold_load_ms:.1f} ms</strong> &middot; {html.escape(mem_str)}</span>
                    </div>
                </div>
                """
            )
            m_col1, m_col2 = st.columns([1.2, 1])
            with m_col1:
                st.caption("Confusion Matrix (Rows = Expected, Columns = Predicted)")
                cm_df = pd.DataFrame(res.confusion_matrix).T
                st.dataframe(cm_df, width="stretch")
            with m_col2:
                st.caption("Per-Class Precision, Recall & F1")
                cls_df = pd.DataFrame(res.per_class).T.round(3)
                st.dataframe(cls_df, width="stretch")

    with st.expander("Inspect Side-by-Side Predictions"):
        st.dataframe(
            predictions_df[
                ["id", "display_name", "expected", "predicted", "score", "latency_ms", "correct", "text"]
            ].rename(
                columns={
                    "id": "Sample ID",
                    "display_name": "Model",
                    "expected": "Expected",
                    "predicted": "Predicted",
                    "score": "Model Score",
                    "latency_ms": "Latency (ms)",
                    "correct": "Match",
                    "text": "Customer Message",
                }
            ),
            width="stretch",
            hide_index=True,
        )

