"""Developer AI Model Playground page for independent interactive experimentation."""

import html
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from config.settings import CLASSIFICATION_HYPOTHESIS_TEMPLATE
from core.playground import (
    PLAYGROUND_DEFAULT_LABELS,
    PLAYGROUND_MAX_INPUT_CHARS,
    build_experiment_record,
    experiments_to_csv_bytes,
    experiments_to_json_bytes,
)
from ui.components import (
    badge_html,
    get_ticket_service,
    render_empty_state,
    render_html,
    render_kpi_grid,
    render_page_header,
    render_panel_header,
    render_section_header,
)

PLAYGROUND_PRESETS = [
    ("EN Billing", "My payment was deducted twice for the same order and invoice #4821 shows pending."),
    ("Mixed Praise", "Delivery arrived a day early and everything works great, though setup docs were dense."),
    ("EN Outage", "Complete production outage across the API gateway for 20 minutes blocking our engineering team."),
    ("HI Billing", "मेरे ऑर्डर के लिए पैसे दो बार काट लिए गए हैं, कृपया जांच करें।"),
]


def _set_pg_sample(sample_text: str) -> None:
    st.session_state["pg_input_text"] = sample_text


def _render_single_run_output(run: Dict[str, Any], title_prefix: str = "") -> None:
    """Render actual output, scores, revision, device, and separate load/inference telemetry."""
    status = run["status"]
    role_tag = "Experimental" if run.get("is_experimental") else "Production"
    status_tone = "green" if status == "SUCCESS" else "red"
    rev_short = str(run.get("model_revision") or "main")[:12]
    size_str = (
        f"{run['weights_memory_mb']:.1f} MB"
        if run.get("weights_memory_mb") is not None
        else "Unmeasured"
    )
    load_label = (
        f"{run['load_time_ms']:.1f} ms (Cold)"
        if not run.get("was_cached") and run["load_time_ms"] > 0
        else (
            f"0.0 ms (Cached · init {run['init_load_time_ms']:.1f} ms)"
            if run.get("init_load_time_ms") is not None
            else "0.0 ms (Cached)"
        )
    )

    heading = f"{title_prefix}{run['display_name']}"
    render_html(
        f"""
        <div class="saas-card saas-card--compact">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;">
                <div>
                    <div class="saas-label">{html.escape(run['task'])} &middot; {html.escape(role_tag)}</div>
                    <div class="saas-value">{html.escape(heading)}</div>
                    <div class="saas-meta"><code>{html.escape(run['model_id'])}</code> &middot; rev <code>{html.escape(rev_short)}</code></div>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                    {badge_html(status, status_tone)}
                    {badge_html(f"Device: {run['device']}", "blue")}
                </div>
            </div>
        </div>
        """
    )

    render_kpi_grid(
        [
            {
                "label": "Inference Latency",
                "value": f"{run['inference_time_ms']:.1f} ms",
                "meta": "Measured forward execution",
                "tone_cls": "is-accent",
            },
            {
                "label": "Model Load Time",
                "value": f"{run['load_time_ms']:.1f} ms",
                "meta": load_label,
                "tone_cls": "is-accent",
            },
            {
                "label": "Device & Size",
                "value": str(run["device"]).upper(),
                "meta": f"Weights: {size_str}",
                "tone_cls": "is-accent",
            },
            {
                "label": "Predicted Output",
                "value": str(run["predicted_label"])[:24],
                "meta": (
                    f"Score: {run['top_score']:.4f}"
                    if run.get("top_score") is not None
                    else f"Rev: {rev_short}"
                ),
                "tone_cls": "is-ok" if status == "SUCCESS" else "is-danger",
            },
        ]
    )

    if status != "SUCCESS":
        st.error(f"Execution failed: {run['error_message']}")
        return

    task = run["task"]
    if task in ("zero-shot-classification", "sentiment-analysis") and run.get("ranked_scores"):
        with st.container(border=True):
            st.markdown("**Predicted Labels & Uncalibrated Scores**")
            for item in run["ranked_scores"]:
                sc = float(item["score"])
                st.progress(min(max(sc, 0.0), 1.0), text=f"{item['label']} — {sc:.4f}")
    elif task == "sentence-embedding":
        with st.container(border=True):
            st.markdown(f"**Embedding Output ({run.get('dimensions', 0)} dimensions)**")
            st.code(str(run.get("vector_preview", [])), language="json")
    elif task == "translation":
        with st.container(border=True):
            st.markdown("**Translated Text**")
            st.write(run.get("translated_text", ""))

    raw_exp = st.expander(
        "Raw Model Output JSON",
        expanded=False,
        key=f"pg_raw_json_exp_{run.get('model_key', 'run')}_{title_prefix.strip() or 'single'}",
        on_change="rerun",
    )
    if raw_exp.open:
        with raw_exp:
            st.json(run.get("raw_output"))


def _render_task_parameter_controls(task: str, key_prefix: str) -> Dict[str, Any]:
    """Render genuine task-supported parameter widgets and return validated dict."""
    if task == "zero-shot-classification":
        labels_txt = st.text_area(
            "Candidate Labels (comma or newline separated)",
            value=PLAYGROUND_DEFAULT_LABELS,
            height=70,
            key=f"{key_prefix}_zs_labels",
        )
        c1, c2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
        template_txt = c1.text_input(
            "Hypothesis Template (must include {})",
            value=CLASSIFICATION_HYPOTHESIS_TEMPLATE,
            key=f"{key_prefix}_zs_tmpl",
        )
        multi_lbl = c2.checkbox(
            "Multi-label (independent probabilities)",
            value=False,
            key=f"{key_prefix}_zs_multi",
        )
        return {
            "candidate_labels": labels_txt,
            "hypothesis_template": template_txt,
            "multi_label": multi_lbl,
        }

    if task == "sentiment-analysis":
        ret_all = st.checkbox(
            "Return scores for all sentiment classes (top_k=None)",
            value=True,
            key=f"{key_prefix}_sent_all",
        )
        return {"return_all_scores": ret_all}

    if task == "sentence-embedding":
        dims = st.slider(
            "Vector Preview Dimensions",
            min_value=4,
            max_value=32,
            value=12,
            step=4,
            key=f"{key_prefix}_emb_dims",
        )
        return {"preview_dims": dims}

    if task == "translation":
        max_tok = st.slider(
            "Max New Generated Tokens",
            min_value=16,
            max_value=256,
            value=128,
            step=16,
            key=f"{key_prefix}_tr_toks",
        )
        return {"max_new_tokens": max_tok}

    return {}


def render() -> None:
    """Render the developer-focused AI Model Playground workspace."""
    service = get_ticket_service()
    all_models = service.ensure_model_lab_presets()

    render_page_header(
        "Model Playground",
        "Experiment with registered Hugging Face models, test custom parameters, and compare models side-by-side without affecting production support queues.",
        eyebrow="Developer Sandbox",
    )

    render_html(
        """
        <div class="saas-card saas-card--compact">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <span class="saas-meta" style="margin:0;">
                    <strong>Isolated Sandbox:</strong> Reuses Swapdel's shared cached <code>ModelManager</code>. Never persists support tickets or auto-promotes experimental models to production.
                </span>
                <span class="pill pill-blue">Live Model Execution</span>
            </div>
        </div>
        """
    )

    if "playground_history" not in st.session_state:
        st.session_state["playground_history"] = []

    model_map = {m["key"]: m for m in all_models}
    keys_ordered = list(model_map.keys())

    def _fmt_model_option(k: str) -> str:
        m = model_map[k]
        tag = "Experimental" if m["is_experimental"] else "Production"
        return f"{m['display_name']} · {m['model_id']} [{m['task']} · {m['status']} · {tag}]"

    # --- Model Selection (device selector stays fixed in place across modes) ---
    render_section_header(
        "Model & Runtime Configuration",
        "Choose single or side-by-side inference with task-native parameters",
    )
    with st.container(border=True):
        mode_c1, mode_c2 = st.columns([2.4, 1.0], vertical_alignment="bottom")
        mode = mode_c1.radio(
            "Playground Mode",
            ["Single Model Inference", "Side-by-Side Comparison"],
            horizontal=True,
            key="pg_mode",
        )
        cuda_ok = service.is_cuda_available()
        dev_opts = ["cpu", "cuda"] if cuda_ok else ["cpu"]
        device_pref = mode_c2.selectbox("Execution Device", dev_opts, key="pg_device_pref")

        if mode == "Side-by-Side Comparison":
            col_sel1, col_sel2 = st.columns(2, gap="medium")
            with col_sel1:
                model_a_key = st.selectbox(
                    "Model A",
                    options=keys_ordered,
                    format_func=_fmt_model_option,
                    key="pg_model_a",
                )
            active_task = model_map[model_a_key]["task"]
            compatible_b = [k for k in keys_ordered if model_map[k]["task"] == active_task]
            default_b_idx = 1 if len(compatible_b) > 1 else 0
            with col_sel2:
                model_b_key = st.selectbox(
                    "Model B (Compatible Task)",
                    options=compatible_b,
                    index=default_b_idx,
                    format_func=_fmt_model_option,
                    key="pg_model_b",
                )
        else:
            model_b_key = None
            model_a_key = st.selectbox(
                "Select Registered Model",
                options=keys_ordered,
                format_func=_fmt_model_option,
                key="pg_model_a",
            )
            active_task = model_map[model_a_key]["task"]

    # --- Large Input Editor ---
    with st.container(border=True):
        render_panel_header("Input Text Editor", "Load a sample preset or type custom text to test")
        preset_cols = st.columns(len(PLAYGROUND_PRESETS))
        for idx, (pcol, (plabel, ptext)) in enumerate(zip(preset_cols, PLAYGROUND_PRESETS)):
            pcol.button(
                plabel,
                key=f"pg_preset_{idx}",
                on_click=_set_pg_sample,
                args=(ptext,),
                width="stretch",
            )

        if "pg_input_text" not in st.session_state:
            st.session_state["pg_input_text"] = PLAYGROUND_PRESETS[0][1]

        input_text = st.text_area(
            "Model Input Text",
            height=165,
            max_chars=PLAYGROUND_MAX_INPUT_CHARS,
            placeholder="Enter custom text, support ticket, prompt, or foreign-language message...",
            label_visibility="collapsed",
            key="pg_input_text",
        )

    # --- Supported Task Parameters ---
    with st.container(border=True):
        render_panel_header(
            f"Inference Parameters ({active_task})",
            "Validated against active Hugging Face task pipeline",
        )
        params_dict = _render_task_parameter_controls(active_task, key_prefix=f"pg_{active_task}")

    run_label = (
        "Run Side-by-Side Comparison →"
        if mode == "Side-by-Side Comparison"
        else "Run Inference →"
    )
    if st.button(run_label, type="primary", key="pg_run_btn", width="stretch"):
        try:
            if mode == "Side-by-Side Comparison" and model_b_key is not None:
                with st.spinner("Running same input through both compatible models..."):
                    run_a, run_b = service.compare_playground_models(
                        model_key_a=model_a_key,
                        model_key_b=model_b_key,
                        text=input_text,
                        params=params_dict,
                        device_preference=device_pref,
                    )
                runs = [run_a, run_b]
                exp = build_experiment_record(
                    mode="compare",
                    task=active_task,
                    text=input_text,
                    params=run_a.get("params_used", params_dict),
                    device_preference=device_pref,
                    runs=runs,
                )
            else:
                with st.spinner(f"Executing {model_map[model_a_key]['model_id']}..."):
                    run_res = service.run_playground_model(
                        model_key=model_a_key,
                        text=input_text,
                        params=params_dict,
                        device_preference=device_pref,
                    )
                runs = [run_res]
                exp = build_experiment_record(
                    mode="single",
                    task=active_task,
                    text=input_text,
                    params=run_res.get("params_used", params_dict),
                    device_preference=device_pref,
                    runs=runs,
                )

            st.session_state["playground_last_exp"] = exp
            st.session_state["playground_history"].insert(0, exp)
            st.session_state["playground_history"] = st.session_state["playground_history"][:50]
        except Exception as exc:
            st.error(f"Playground execution error: {exc}")

    # --- Output Panel ---
    last_exp = st.session_state.get("playground_last_exp")
    if last_exp:
        runs = last_exp["runs"]
        render_section_header(
            "Execution Output & Metrics",
            f"Mode: {last_exp['mode']} · Task: {last_exp['task']}",
        )
        if last_exp["mode"] == "compare" and len(runs) == 2:
            cmp_rows = [
                {
                    "Slot": "Model A" if idx == 0 else "Model B",
                    "Model ID": r["model_id"],
                    "Revision": str(r["model_revision"])[:12],
                    "Status": r["status"],
                    "Predicted Label": r["predicted_label"],
                    "Score": f"{r['top_score']:.4f}" if r.get("top_score") is not None else "—",
                    "Inference (ms)": round(float(r["inference_time_ms"]), 2),
                    "Load Time (ms)": round(float(r["load_time_ms"]), 2),
                    "Device": r["device"],
                    "Size (MB)": (
                        round(float(r["weights_memory_mb"]), 1)
                        if r.get("weights_memory_mb") is not None
                        else "Unavailable"
                    ),
                }
                for idx, r in enumerate(runs)
            ]
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

            if runs[0]["status"] == "SUCCESS" and runs[1]["status"] == "SUCCESS":
                diff_ms = abs(runs[0]["inference_time_ms"] - runs[1]["inference_time_ms"])
                faster = runs[0] if runs[0]["inference_time_ms"] <= runs[1]["inference_time_ms"] else runs[1]
                st.caption(
                    f"Measured latency delta: **{faster['display_name']}** completed inference {diff_ms:.1f} ms faster."
                )

            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                _render_single_run_output(runs[0], title_prefix="Model A · ")
            with c_right:
                _render_single_run_output(runs[1], title_prefix="Model B · ")
        else:
            _render_single_run_output(runs[0])
    else:
        render_empty_state(
            "Ready for interactive model experimentation",
            "Select a registered model, configure parameters above, and click Run Inference → to inspect live outputs and latencies.",
        )

    # --- Session Experiment History ---
    history: List[Dict[str, Any]] = st.session_state.get("playground_history", [])
    render_section_header(
        "Session Experiment History",
        f"{len(history)} run(s) recorded in this browser session",
    )
    if not history:
        st.caption("No Playground experiments recorded in this session yet.")
        return

    hist_rows = []
    for exp in history:
        models_str = " vs ".join(r["model_id"] for r in exp["runs"])
        statuses_str = ", ".join(r["status"] for r in exp["runs"])
        lat_str = ", ".join(f"{r['inference_time_ms']:.1f}ms" for r in exp["runs"])
        preview = exp["text"] if len(exp["text"]) <= 64 else f"{exp['text'][:61]}..."
        hist_rows.append(
            {
                "Exp ID": exp["experiment_id"],
                "Time": exp["timestamp_utc"],
                "Mode": exp["mode"],
                "Task": exp["task"],
                "Model(s)": models_str,
                "Status": statuses_str,
                "Latency": lat_str,
                "Input": preview,
            }
        )
    st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)

    exp_ids = [e["experiment_id"] for e in history]
    exp_by_id = {e["experiment_id"]: e for e in history}
    h1, h2, h3, h4, h5 = st.columns(
        [1.8, 1.15, 0.9, 0.9, 0.95], vertical_alignment="bottom"
    )
    sel_exp_id = h1.selectbox(
        "Experiment to Replay",
        options=exp_ids,
        label_visibility="collapsed",
        key="pg_hist_select",
    )
    if h2.button("Re-run Experiment →", key="pg_rerun_btn", type="secondary", width="stretch"):
        chosen_exp = exp_by_id[sel_exp_id]
        try:
            if chosen_exp["mode"] == "compare" and len(chosen_exp["runs"]) == 2:
                ra, rb = service.compare_playground_models(
                    model_key_a=chosen_exp["runs"][0]["model_key"],
                    model_key_b=chosen_exp["runs"][1]["model_key"],
                    text=chosen_exp["text"],
                    params=chosen_exp["params"],
                    device_preference=chosen_exp["device_preference"],
                )
                replay_runs = [ra, rb]
            else:
                rr = service.run_playground_model(
                    model_key=chosen_exp["runs"][0]["model_key"],
                    text=chosen_exp["text"],
                    params=chosen_exp["params"],
                    device_preference=chosen_exp["device_preference"],
                )
                replay_runs = [rr]
            re_exp = build_experiment_record(
                mode=chosen_exp["mode"],
                task=chosen_exp["task"],
                text=chosen_exp["text"],
                params=chosen_exp["params"],
                device_preference=chosen_exp["device_preference"],
                runs=replay_runs,
            )
            st.session_state["playground_last_exp"] = re_exp
            st.session_state["playground_history"].insert(0, re_exp)
            st.session_state["playground_history"] = st.session_state["playground_history"][:50]
            st.rerun()
        except Exception as exc:
            st.error(f"Replay failed: {exc}")

    h3.download_button(
        "Export CSV",
        data=lambda: experiments_to_csv_bytes(history),
        file_name="swapdel_playground_experiments.csv",
        mime="text/csv",
        key="pg_export_csv",
        width="stretch",
    )
    h4.download_button(
        "Export JSON",
        data=lambda: experiments_to_json_bytes(history),
        file_name="swapdel_playground_experiments.json",
        mime="application/json",
        key="pg_export_json",
        width="stretch",
    )
    if h5.button("Clear History", key="pg_clear_hist", type="secondary", width="stretch"):
        st.session_state["playground_history"] = []
        st.session_state.pop("playground_last_exp", None)
        st.rerun()
