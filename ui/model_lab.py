"""Model Lab page: compare pretrained Hugging Face models on held-out support tickets."""

import html
from typing import Any, List, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from config.settings import CLASSIFICATION_HYPOTHESIS_TEMPLATE, UNCERTAIN_SCORE_THRESHOLD
from core.model_manager import SUPPORTED_TASKS
from core.versioning import ModelConfigSpec
from evaluation.dev_dataset import DEV_EVAL_DATASET
from evaluation.lab_dataset import LAB_EVAL_DATASET
from ui.components import (
    badge_html,
    get_ticket_service,
    render_empty_state,
    render_html,
    render_kpi_grid,
    render_page_header,
    render_panel_header,
    render_section_header,
    style_swapdel_chart,
)

TASK_LABELS = {
    "sentiment-analysis": "Sentiment Analysis (POSITIVE / NEGATIVE / NEUTRAL)",
    "zero-shot-classification": "Zero-Shot Ticket Classification (7 Categories)",
}

DATASETS = {
    "Model Lab Held-Out Test Set (n=21)": LAB_EVAL_DATASET,
    "Phase 4 Development Eval Set (n=28)": DEV_EVAL_DATASET,
}


@st.cache_data(max_entries=16, show_spinner=False)
def _build_lab_grouped_chart_cached(
    rows: Tuple[Tuple[Any, ...], ...],
    value_cols: Tuple[str, ...],
    palette: Tuple[str, ...],
    x_title: str,
    val_format: str,
) -> alt.Chart:
    """Build and cache light-mode grouped horizontal bar chart for Model Lab metrics."""
    cols_list = list(value_cols)
    df_in = pd.DataFrame(rows, columns=["Model"] + cols_list)
    melted = df_in.melt(
        id_vars=["Model"],
        value_vars=cols_list,
        var_name="Metric",
        value_name="Value",
    )
    model_order = df_in["Model"].tolist()
    chart = (
        alt.Chart(melted)
        .mark_bar(height=12, cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            y=alt.Y(
                "Model:N",
                sort=model_order,
                title=None,
                axis=alt.Axis(labelLimit=130, labelColor="#334155", labelFontSize=11, domain=False, ticks=False),
            ),
            yOffset=alt.YOffset("Metric:N", sort=cols_list),
            x=alt.X(
                "Value:Q",
                title=x_title,
                axis=alt.Axis(gridColor="#F1F5F9", domainColor="#E2E8F0", labelColor="#64748B", titleColor="#64748B", titleFontSize=11),
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(domain=cols_list, range=list(palette)),
                legend=alt.Legend(
                    orient="bottom",
                    direction="horizontal",
                    title=None,
                    symbolType="square",
                    labelColor="#475569",
                    labelFontSize=11,
                ),
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Metric:N"),
                alt.Tooltip("Value:Q", format=val_format),
            ],
        )
    )
    return style_swapdel_chart(chart, height=220, right_pad=16)


def _build_lab_grouped_chart(
    summary_df: pd.DataFrame,
    value_cols: List[str],
    palette: List[str],
    x_title: str,
    val_format: str,
) -> alt.Chart:
    rows = tuple(summary_df[["Model"] + value_cols].itertuples(index=False, name=None))
    return _build_lab_grouped_chart_cached(
        rows,
        tuple(value_cols),
        tuple(palette),
        x_title,
        val_format,
    )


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
        <div class="saas-card saas-card--compact">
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
    render_section_header(
        "Benchmark Setup & Candidates",
        "Choose 2+ compatible models or register an experimental Hub repo",
    )
    col_cfg, col_add = st.columns([1.35, 1], gap="medium")
    with col_cfg:
        with st.container(border=True):
            render_panel_header(
                "1. Select Compatible Models to Compare",
                "Evaluate registered production & experimental candidates on identical samples",
            )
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

            lab_ms_key = f"lab_models_{selected_task}"
            default_sel = (
                None if lab_ms_key in st.session_state else list(key_to_meta.keys())[:2]
            )
            selected_keys = st.multiselect(
                "Compatible Models (select 2 or more)",
                options=list(key_to_meta.keys()),
                default=default_sel,
                format_func=_fmt_model,
                key=lab_ms_key,
            )

            dataset_name = st.selectbox(
                "Evaluation Dataset",
                list(DATASETS.keys()),
                key="lab_dataset_select",
            )
            dataset = DATASETS[dataset_name]

            cuda_ready = service.is_cuda_available()
            c_dev, c_cold = st.columns(2, vertical_alignment="bottom")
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
            render_panel_header(
                "2. Add Hugging Face Model ID",
                "Register an experimental repository ID safely for lab benchmarking",
            )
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

            if st.button(
                "Browse Hugging Face Explorer →",
                key="lab_browse_explorer_btn",
                type="secondary",
                width="stretch",
            ):
                st.session_state["registry_subview"] = "Hugging Face Model Explorer"
                st.session_state["active_page"] = "Model Registry"
                st.rerun()

    # --- Preview Held-Out Evaluation Dataset (lazy DataFrame build when expanded) ---
    ds_exp = st.expander(
        f"Inspect {dataset_name} ({len(dataset)} labeled samples)",
        expanded=False,
        key="lab_inspect_dataset_exp",
        on_change="rerun",
    )
    if ds_exp.open:
        with ds_exp:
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
        render_empty_state(
            "Ready to benchmark models",
            "Select two or more models for a task above and click Run Model Comparison → to measure real latency, accuracy, F1, and confusion matrices.",
        )
    else:
        results = last_run["results"]
        summary_df: pd.DataFrame = last_run["summary_df"]
        predictions_df: pd.DataFrame = last_run["predictions_df"]

        best_f1 = max(results, key=lambda r: r.macro_f1)
        fastest_warm = min(results, key=lambda r: r.warm_avg_latency_ms)

        render_section_header(
            "Benchmark Highlights",
            f"{last_run['task']} · {last_run['dataset_name']}",
        )
        render_kpi_grid(
            [
                {
                    "label": "Best Macro F1",
                    "value": f"{best_f1.macro_f1:.3f}",
                    "meta": best_f1.display_name,
                    "tone_cls": "is-ok",
                },
                {
                    "label": "Fastest Warm Latency",
                    "value": f"{fastest_warm.warm_avg_latency_ms:.1f} ms",
                    "meta": fastest_warm.display_name,
                    "tone_cls": "is-accent",
                },
                {
                    "label": "Models Compared",
                    "value": str(len(results)),
                    "meta": last_run["task"],
                    "tone_cls": "is-accent",
                },
                {
                    "label": "Test Samples",
                    "value": str(len(results[0].predictions)),
                    "meta": last_run["dataset_name"],
                    "tone_cls": "is-accent",
                },
            ]
        )

        render_section_header(
            "Side-by-Side Comparison Table",
            "Precision, Recall, Macro F1, cold load, and warm average latency",
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        c_exp1, c_exp2, _ = st.columns([1.3, 1.4, 3.3])
        c_exp1.download_button(
            "Export Summary CSV",
            data=lambda: summary_df.to_csv(index=False).encode("utf-8"),
            file_name="swapdel_model_lab_summary.csv",
            mime="text/csv",
            width="stretch",
        )
        c_exp2.download_button(
            "Export Predictions CSV",
            data=lambda: predictions_df.to_csv(index=False).encode("utf-8"),
            file_name="swapdel_model_lab_predictions.csv",
            mime="text/csv",
            width="stretch",
        )

        render_section_header("Quality & Latency Charts", "Aligned visual comparison across benchmarked models")
        chart_l, chart_r = st.columns(2, gap="medium")
        with chart_l:
            with st.container(border=True):
                render_panel_header("Accuracy & Macro F1", "Classification quality scores on selected dataset")
                st.altair_chart(
                    _build_lab_grouped_chart(
                        summary_df,
                        ["Accuracy", "Macro F1"],
                        ["#2563EB", "#0F172A"],
                        "Score (0 – 1)",
                        ".3f",
                    ),
                    width="stretch",
                    theme=None,
                )

        with chart_r:
            with st.container(border=True):
                render_panel_header("Latency Profile (ms)", "Cold first-inference vs. warm average per sample")
                st.altair_chart(
                    _build_lab_grouped_chart(
                        summary_df,
                        ["Cold 1st Inf (ms)", "Warm Avg Inf (ms)"],
                        ["#D97706", "#2563EB"],
                        "Latency (ms)",
                        ".1f",
                    ),
                    width="stretch",
                    theme=None,
                )

        render_section_header("Per-Model Confusion Matrix & Class Metrics", "Inspect expected vs predicted matrix and class F1")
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
                    <div class="saas-card saas-card--compact">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                            <span><strong>{html.escape(res.model_id)}</strong> &middot; {badge_html(res.device_used, 'blue')}</span>
                            <span class="saas-meta" style="margin:0;">Cold load: <strong>{res.cold_load_ms:.1f} ms</strong> &middot; {html.escape(mem_str)}</span>
                        </div>
                    </div>
                    """
                )
                m_col1, m_col2 = st.columns([1.2, 1], gap="medium")
                with m_col1:
                    with st.container(border=True):
                        render_panel_header("Confusion Matrix", "Rows = Expected, Columns = Predicted")
                        cm_df = pd.DataFrame(res.confusion_matrix).T
                        st.dataframe(cm_df, width="stretch")
                with m_col2:
                    with st.container(border=True):
                        render_panel_header("Per-Class Metrics", "Precision, Recall & F1")
                        cls_df = pd.DataFrame(res.per_class).T.round(3)
                        st.dataframe(cls_df, width="stretch")

        pred_exp = st.expander(
            "Inspect Side-by-Side Predictions",
            expanded=False,
            key="lab_inspect_preds_exp",
            on_change="rerun",
        )
        if pred_exp.open:
            with pred_exp:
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

    # --- Section 3: Configuration Comparison & Automated Regression Gate ---
    render_section_header(
        "Configuration Comparison & Automated Regression Gate",
        "Compare proposed candidate settings against active baseline before queueing promotion",
    )
    eval_task = st.selectbox(
        "Regression Check Task",
        ["sentiment-analysis", "zero-shot-classification"],
        key="reg_task_select",
    )
    prod_slot = "sentiment" if eval_task == "sentiment-analysis" else "classification"
    active_meta = next((m for m in all_models if m["key"] == prod_slot), None)

    c_base, c_cand = st.columns(2, gap="medium")
    with c_base:
        with st.container(border=True):
            render_panel_header("Configuration A (Active Baseline)", "Production model & threshold baseline")
            base_id = st.text_input(
                "Baseline Model ID",
                value=active_meta["model_id"] if active_meta else "",
                key="reg_base_id",
            )
            base_rev = st.text_input(
                "Baseline Revision / SHA",
                value=active_meta.get("resolved_revision") or "main" if active_meta else "main",
                key="reg_base_rev",
            )
            base_thresh = st.number_input(
                "Baseline Uncertain Threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(UNCERTAIN_SCORE_THRESHOLD),
                step=0.05,
                key="reg_base_thresh",
                disabled=(eval_task != "zero-shot-classification"),
            )

    with c_cand:
        with st.container(border=True):
            render_panel_header("Configuration B (Proposed Candidate)", "Candidate model, revision & threshold")
            default_cand = (
                "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
                if eval_task == "sentiment-analysis"
                else (active_meta["model_id"] if active_meta else "")
            )
            cand_id = st.text_input("Candidate Model ID", value=default_cand, key="reg_cand_id")
            cand_rev = st.text_input("Candidate Revision / SHA", value="main", key="reg_cand_rev")
            cand_thresh = st.number_input(
                "Candidate Uncertain Threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(UNCERTAIN_SCORE_THRESHOLD),
                step=0.05,
                key="reg_cand_thresh",
                disabled=(eval_task != "zero-shot-classification"),
            )
            cand_tmpl = st.text_input(
                "Candidate Hypothesis Template",
                value=CLASSIFICATION_HYPOTHESIS_TEMPLATE,
                key="reg_cand_tmpl",
                disabled=(eval_task != "zero-shot-classification"),
            )

    if st.button(
        "Run Automated Regression Evaluation →",
        type="secondary",
        width="stretch",
        key="reg_eval_run_btn",
    ):
        try:
            with st.status("Running automated regression comparison...", expanded=True) as status:
                rep = service.run_regression_evaluation(
                    baseline_spec=ModelConfigSpec(
                        label="Active Baseline",
                        model_id=base_id,
                        task=eval_task,
                        revision=base_rev,
                        uncertain_score_threshold=base_thresh,
                    ),
                    candidate_spec=ModelConfigSpec(
                        label="Proposed Candidate",
                        model_id=cand_id,
                        task=eval_task,
                        revision=cand_rev,
                        uncertain_score_threshold=cand_thresh,
                        hypothesis_template=cand_tmpl,
                    ),
                    dataset=dataset,
                    dataset_name=dataset_name,
                    device_preference=device_pref,
                    measure_cold_start=measure_cold,
                    progress_callback=lambda msg: st.write(f"• {msg}"),
                )
                status.update(
                    label=f"Regression check complete — Verdict: {rep.verdict}",
                    state="complete",
                    expanded=False,
                )
            st.session_state["lab_last_regression"] = rep
        except Exception as exc:
            st.error(f"Regression evaluation failed: {exc}")

    last_reg = st.session_state.get("lab_last_regression")
    if last_reg:
        if last_reg.has_regression:
            st.error(
                "Regression Warning: Proposed candidate performed worse than active baseline — "
                + " | ".join(last_reg.warnings)
            )
        else:
            st.success(
                f"No regression detected ({last_reg.verdict}). Active production model remains unchanged until approved in Model Registry."
            )
        with st.expander("View Generated Regression Evaluation Report (Markdown)", expanded=True):
            st.markdown(last_reg.report_markdown)
        rc1, rc2 = st.columns(2)
        rc1.download_button(
            "Download Evaluation Report (.md)",
            data=lambda: last_reg.report_markdown.encode("utf-8"),
            file_name=f"swapdel_regression_report_{last_reg.report_id or 'latest'}.md",
            mime="text/markdown",
            width="stretch",
        )
        if rc2.button("Queue Candidate in Model Registry (No Auto-Replace)", width="stretch", key="reg_queue_cand_btn"):
            try:
                vid = service.register_candidate_version(
                    model_key=prod_slot,
                    model_id=last_reg.candidate.model_id,
                    revision=last_reg.candidate.requested_revision,
                    uncertain_score_threshold=last_reg.candidate.config_snapshot["uncertain_score_threshold"],
                    hypothesis_template=last_reg.candidate.config_snapshot["hypothesis_template"],
                    regression_report_id=last_reg.report_id,
                )
                st.success(
                    f"Registered Candidate Version #{vid} in Model Registry for explicit approval."
                )
            except Exception as exc:
                st.error(f"Failed to register candidate: {exc}")

    past_reports = service.list_regression_reports(limit=10)
    if past_reports:
        rep_exp = st.expander(
            f"Stored Regression Reports ({len(past_reports)})",
            expanded=False,
            key="lab_past_reports_exp",
            on_change="rerun",
        )
        if rep_exp.open:
            with rep_exp:
                rp_df = pd.DataFrame(past_reports)[
                    [
                        "id",
                        "task",
                        "dataset_name",
                        "baseline_model_id",
                        "candidate_model_id",
                        "accuracy_delta",
                        "macro_f1_delta",
                        "latency_delta_ms",
                        "verdict",
                        "created_at",
                    ]
                ].rename(
                    columns={
                        "id": "Report ID",
                        "task": "Task",
                        "dataset_name": "Dataset",
                        "baseline_model_id": "Baseline Model",
                        "candidate_model_id": "Candidate Model",
                        "accuracy_delta": "Acc Delta",
                        "macro_f1_delta": "F1 Delta",
                        "latency_delta_ms": "Lat Delta (ms)",
                        "verdict": "Verdict",
                        "created_at": "Created",
                    }
                )
                st.dataframe(rp_df, width="stretch", hide_index=True)

