"""Hugging Face Model Explorer UI component for safe discovery, evaluation, and handoff."""

import html
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from config.settings import EXPERIMENTAL_MODEL_MAX_MB, HUB_EXPLORER_MAX_SAMPLE_CHARS
from core.hub_explorer import (
    DEFAULT_CONTROLLED_PROMPTS,
    EXPLORER_FRAMEWORK_FILTERS,
    EXPLORER_LANGUAGE_FILTERS,
    EXPLORER_LICENSE_FILTERS,
    EXPLORER_SIZE_FILTERS,
    EXPLORER_TASK_FILTERS,
)
from core.model_manager import SUPPORTED_TASKS
from ui.components import (
    badge_html,
    render_empty_state,
    render_html,
    render_panel_header,
    render_section_header,
)

_MIN_DOWNLOAD_OPTIONS = {
    "Any downloads": 0,
    "1,000+ downloads": 1_000,
    "10,000+ downloads": 10_000,
    "100,000+ downloads": 100_000,
    "1,000,000+ downloads": 1_000_000,
}

_SWAPDEL_TASK_LABELS = {
    "zero-shot-classification": "Zero-Shot Classification",
    "sentiment-analysis": "Sentiment / Text Classification",
    "sentence-embedding": "Sentence Embedding",
    "translation": "Translation (Seq2Seq)",
}


def _fmt_count(val: Any) -> str:
    return f"{int(val):,}" if isinstance(val, (int, float)) else "Unavailable"


def _select_explorer_model(model_id: str) -> None:
    st.session_state["explorer_selected_model_id"] = model_id
    st.session_state["exp_manual_repo_id"] = model_id


def _handoff_to_model_lab(service, model_id: str, swapdel_task: str, display_name: str = "") -> None:
    """Safely register model metadata without downloading and navigate to Model Lab pre-selected."""
    reg = service.register_lab_model(
        model_id=model_id,
        task=swapdel_task,
        validate_now=False,
        display_name=display_name or None,
        description=f"Added from Hugging Face Model Explorer ({swapdel_task}).",
    )
    st.session_state["lab_task_select"] = swapdel_task
    existing_keys = list(st.session_state.get(f"lab_models_{swapdel_task}") or [])
    prod_default = (
        "sentiment"
        if swapdel_task == "sentiment-analysis"
        else (
            "classification"
            if swapdel_task == "zero-shot-classification"
            else ("embedding" if swapdel_task == "sentence-embedding" else "translator")
        )
    )
    updated_keys = [prod_default] if prod_default not in existing_keys else list(existing_keys)
    if reg["key"] not in updated_keys:
        updated_keys.append(reg["key"])
    st.session_state[f"lab_models_{swapdel_task}"] = updated_keys
    if swapdel_task in ("sentiment-analysis", "zero-shot-classification"):
        st.session_state["reg_task_select"] = swapdel_task
        st.session_state["reg_cand_id"] = model_id
    st.session_state["lab_flash"] = (
        f"Prepared '{model_id}' ({swapdel_task}) for Model Lab comparison (not auto-downloaded)."
    )
    st.session_state["active_page"] = "Model Lab"
    st.rerun()


def render_explorer_section(service) -> None:
    """Render the safe Hugging Face Hub discovery, filter, card, and action UI."""
    render_html(
        """
        <div class="saas-card saas-card--compact">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <span class="saas-meta" style="margin:0;">
                    <strong>Safe Discovery Policy:</strong> Metadata searches never download model weights. Supported architectures only · <code>trust_remote_code=False</code> enforced · Explicit confirmation required before downloads.
                </span>
                <span class="pill pill-blue">Hub API (Cached)</span>
            </div>
        </div>
        """
    )

    if flash := st.session_state.pop("explorer_flash", None):
        st.success(flash)

    with st.container(border=True):
        render_panel_header(
            "Discover Public Hugging Face Models",
            "Filter by task, parameter budget, language, license, downloads, and framework",
        )
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.8, 1.2, 1.1, 1.0], vertical_alignment="bottom")
        search_q = r1c1.text_input(
            "Search Query",
            placeholder="e.g. deberta, sentiment, minilm, hindi...",
            key="exp_search_q",
        )
        task_f = r1c2.selectbox("Task Type", list(EXPLORER_TASK_FILTERS), key="exp_task_f")
        size_f = r1c3.selectbox("Model Size", list(EXPLORER_SIZE_FILTERS), key="exp_size_f")
        lang_f = r1c4.selectbox("Language", list(EXPLORER_LANGUAGE_FILTERS), key="exp_lang_f")

        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(
            [1.0, 1.1, 1.0, 0.9, 1.2], vertical_alignment="bottom"
        )
        lic_f = r2c1.selectbox("License", list(EXPLORER_LICENSE_FILTERS), key="exp_lic_f")
        dl_label = r2c2.selectbox(
            "Downloads", list(_MIN_DOWNLOAD_OPTIONS.keys()), key="exp_dl_f"
        )
        fw_f = r2c3.selectbox("Framework", list(EXPLORER_FRAMEWORK_FILTERS), key="exp_fw_f")
        sort_f = r2c4.selectbox("Sort By", ["downloads", "likes", "lastModified"], key="exp_sort_f")
        with r2c5:
            c_btn1, c_btn2 = st.columns(2)
            refresh_clicked = c_btn1.button(
                "Search →", type="primary", key="exp_search_btn", width="stretch"
            )
            if c_btn2.button("Clear Cache", type="secondary", key="exp_clear_cache", width="stretch"):
                service.clear_hub_explorer_cache()
                st.session_state.pop("_explorer_detail_memo", None)
                st.session_state["explorer_flash"] = "Cleared cached Hugging Face Hub metadata."
                st.rerun()

    discovery = st.session_state.get("explorer_last_results")
    if refresh_clicked or discovery is None:
        discovery = service.discover_hub_models(
            search=search_q,
            task_filter=task_f,
            size_filter=size_f,
            language_filter=lang_f,
            license_filter=lic_f,
            min_downloads=_MIN_DOWNLOAD_OPTIONS[dl_label],
            framework_filter=fw_f,
            sort=sort_f,
            limit=18,
        )
        st.session_state["explorer_last_results"] = discovery

    if discovery.get("error"):
        st.warning(discovery["error"])

    models: List[Dict[str, Any]] = discovery.get("models") or []
    cache_tag = " · Cached" if discovery.get("from_cache") else ""
    st.caption(
        f"Showing {len(models)} matching public model(s){cache_tag} (scanned {discovery.get('total_fetched', 0)} Hub entries)."
    )

    if not models:
        render_empty_state(
            "No matching Hugging Face models displayed",
            "Adjust search filters above or inspect a specific public Hugging Face model ID directly below.",
        )
    else:
        for row_start in range(0, len(models), 2):
            pair = models[row_start : row_start + 2]
            cols = st.columns(2, gap="medium")
            for col, item in zip(cols, pair):
                sz_txt = (
                    f"{item['size_mb']:.1f} MB ({item['resource_tier']})"
                    if item.get("size_mb") is not None
                    else "Size unavailable"
                )
                langs_txt = ", ".join(item["languages"][:4]) if item.get("languages") else "Unspecified"
                fws_txt = ", ".join(item["frameworks"][:4]) if item.get("frameworks") else "Unspecified"
                safe_tone = (
                    "red"
                    if item["safety_status"] == "Blocked"
                    else ("green" if item["safety_status"].startswith("Safe") else "amber")
                )
                with col:
                    with st.container(border=True):
                        render_html(
                            f"""
                            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.35rem;">
                                <span class="saas-label">{html.escape(item['author'])} &middot; {html.escape(item['hub_task'])}</span>
                                {badge_html(item['safety_status'], safe_tone)}
                            </div>
                            <div class="saas-value" style="margin-top:0.25rem;">{html.escape(item['model_name'])}</div>
                            <div class="saas-meta"><code>{html.escape(item['model_id'])}</code></div>
                            <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin:0.45rem 0;">
                                {badge_html(f"Downloads: {_fmt_count(item['downloads'])}", "blue")}
                                {badge_html(f"Likes: {_fmt_count(item['likes'])}", "gray")}
                                {badge_html(f"License: {item['license']}", "gray")}
                            </div>
                            <div class="saas-meta"><strong>Size / Resource:</strong> {html.escape(sz_txt)}</div>
                            <div class="saas-meta"><strong>Languages:</strong> {html.escape(langs_txt)} &middot; <strong>Frameworks:</strong> {html.escape(fws_txt)}</div>
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-top:0.5rem;padding-top:0.45rem;border-top:1px solid var(--border-hairline);">
                                <span class="saas-meta" style="margin:0;">Updated: {html.escape(item['last_modified'])}</span>
                                <a href="{html.escape(item['hf_url'])}" target="_blank" style="font-size:0.82rem;font-weight:600;color:var(--accent);text-decoration:none;">Hugging Face &nearr;</a>
                            </div>
                            """
                        )
                        st.button(
                            "View Details & Actions →",
                            key=f"exp_pick_{item['model_id']}",
                            on_click=_select_explorer_model,
                            args=(item["model_id"],),
                            width="stretch",
                        )

    # --- Direct Repo ID Inspection & Action Workbench ---
    render_section_header(
        "Model Details & Controlled Actions",
        "Inspect architecture, safety policy, and run confirmation-gated inference",
    )
    if "exp_manual_repo_id" not in st.session_state:
        st.session_state["exp_manual_repo_id"] = st.session_state.get(
            "explorer_selected_model_id", ""
        )
    manual_c1, manual_c2 = st.columns([3.0, 1.1], vertical_alignment="bottom")
    target_id = manual_c1.text_input(
        "Inspect Model ID",
        placeholder="Click 'View Details & Actions' on any card above or enter owner/model-name...",
        key="exp_manual_repo_id",
    )
    inspect_btn = manual_c2.button(
        "Fetch Full Hub Metadata",
        key="exp_fetch_detail_btn",
        type="secondary",
        width="stretch",
    )

    active_id = target_id.strip()
    if inspect_btn and active_id:
        st.session_state["explorer_selected_model_id"] = active_id
        st.session_state.pop("_explorer_detail_memo", None)

    if not active_id:
        return

    _render_explorer_workbench_fragment(service, active_id, force_refresh=inspect_btn)


@st.fragment
def _render_explorer_workbench_fragment(
    service, active_id: str, force_refresh: bool = False
) -> None:
    """Fragment-isolated inspector so compat/inference tests don't rerun all 18 Hub cards."""
    detail: Dict[str, Any] = {}
    detail_err = ""
    detail_memo = st.session_state.get("_explorer_detail_memo") or {}
    if not force_refresh and detail_memo.get("model_id") == active_id:
        detail = detail_memo["detail"]
        detail_err = detail_memo["error"]
    else:
        try:
            detail = service.get_hub_model_details(active_id)
        except Exception as exc:
            detail_err = str(exc)
        st.session_state["_explorer_detail_memo"] = {
            "model_id": active_id,
            "detail": detail,
            "error": detail_err,
        }

    if detail_err:
        st.warning(f"Live Hub metadata unavailable for `{active_id}`: {detail_err}")
        detail = {
            "model_id": active_id,
            "model_name": active_id.split("/")[-1],
            "author": active_id.split("/")[0] if "/" in active_id else "unknown",
            "downloads": None,
            "likes": None,
            "hub_task": "unspecified",
            "swapdel_task": None,
            "license": "unknown",
            "languages": [],
            "frameworks": [],
            "size_mb": None,
            "size_source": "Unavailable",
            "estimated_ram_mb": None,
            "last_modified": "Unavailable",
            "hf_url": f"https://huggingface.co/{active_id}",
            "architectures": [],
            "has_remote_code": False,
            "architecture_note": "Metadata unavailable",
            "resource_tier": "Unknown",
            "safety_status": "Verify Config Before Load",
            "safety_block_reason": "",
            "already_cached_locally": False,
        }

    sz_label = (
        f"{detail['size_mb']:.1f} MB ({detail['size_source']})"
        if detail.get("size_mb") is not None
        else "Unavailable from Hub metadata"
    )
    ram_label = (
        f"~{detail['estimated_ram_mb']:.1f} MB runtime RAM est."
        if detail.get("estimated_ram_mb") is not None
        else "RAM estimate unavailable"
    )
    arch_label = (
        ", ".join(detail["architectures"])
        if detail.get("architectures")
        else detail.get("architecture_note", "Unavailable")
    )

    render_html(
        f"""
        <div class="saas-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div class="saas-label">Selected Hub Model &middot; {html.escape(detail['author'])}</div>
                    <div class="saas-value">{html.escape(detail['model_id'])}</div>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                    {badge_html(detail['safety_status'], 'red' if detail['safety_status'] == 'Blocked' else ('green' if detail['safety_status'].startswith('Safe') else 'amber'))}
                    {badge_html('Local Weights Cached' if detail.get('already_cached_locally') else 'Not Downloaded Yet', 'green' if detail.get('already_cached_locally') else 'blue')}
                    <a href="{html.escape(detail['hf_url'])}" target="_blank" style="font-size:0.84rem;font-weight:600;color:var(--accent);text-decoration:none;margin-left:0.3rem;">Open on Hugging Face &nearr;</a>
                </div>
            </div>
            <div class="saas-meta" style="margin-top:0.5rem;">
                <strong>Task:</strong> {html.escape(detail['hub_task'])} &middot;
                <strong>License:</strong> {html.escape(detail['license'])} &middot;
                <strong>Downloads:</strong> {_fmt_count(detail['downloads'])} &middot;
                <strong>Likes:</strong> {_fmt_count(detail['likes'])} &middot;
                <strong>Updated:</strong> {html.escape(detail['last_modified'])}
            </div>
            <div class="saas-meta">
                <strong>Size &amp; Resources:</strong> {html.escape(sz_label)} &middot; {html.escape(ram_label)} &middot; Safety cap: {EXPERIMENTAL_MODEL_MAX_MB:.0f} MB
            </div>
            <div class="saas-meta">
                <strong>Architectures:</strong> <code>{html.escape(arch_label)}</code> &middot;
                <strong>Languages:</strong> {html.escape(', '.join(detail.get('languages') or ['Unspecified']))} &middot;
                <strong>Frameworks:</strong> {html.escape(', '.join(detail.get('frameworks') or ['Unspecified']))}
            </div>
        </div>
        """
    )

    if detail.get("safety_block_reason"):
        st.error(detail["safety_block_reason"])

    default_task = (
        detail["swapdel_task"]
        if detail.get("swapdel_task") in SUPPORTED_TASKS
        else "sentiment-analysis"
    )
    t_idx = list(SUPPORTED_TASKS).index(default_task)
    a1, a2, a3 = st.columns([1.4, 1.3, 1.3], vertical_alignment="bottom")
    chosen_task = a1.selectbox(
        "Target Swapdel Task",
        list(SUPPORTED_TASKS),
        index=t_idx,
        format_func=lambda t: _SWAPDEL_TASK_LABELS.get(t, t),
        key=f"exp_act_task_{active_id}",
    )
    if a2.button(
        "Add to Experimental Registry",
        key=f"exp_add_reg_{active_id}",
        type="secondary",
        disabled=bool(detail.get("has_remote_code")),
        width="stretch",
    ):
        try:
            reg = service.register_lab_model(
                model_id=active_id,
                task=chosen_task,
                validate_now=False,
                display_name=detail.get("model_name"),
                description=f"Explorer Hub candidate ({detail.get('license', 'unknown')}).",
            )
            st.success(f"Registered `{reg['model_id']}` as `{reg['key']}` (weights not downloaded yet).")
        except Exception as exc:
            st.error(f"Could not register model: {exc}")

    if a3.button(
        "Compare in Model Lab →",
        key=f"exp_to_lab_{active_id}",
        type="secondary",
        disabled=bool(detail.get("has_remote_code")),
        width="stretch",
    ):
        try:
            _handoff_to_model_lab(
                service,
                model_id=active_id,
                swapdel_task=chosen_task,
                display_name=detail.get("model_name", ""),
            )
        except Exception as exc:
            st.error(f"Could not open Model Lab: {exc}")

    with st.container(border=True):
        render_panel_header(
            "Compatibility Check & Controlled Inference Test",
            "Explicit download confirmation required unless local weights are already cached",
        )
        cached_ok = bool(detail.get("already_cached_locally"))
        if cached_ok:
            st.caption("Model weights are already present in local cache.")
            confirmed = True
        else:
            sz_note = (
                f"~{detail['size_mb']:.1f} MB download / ~{detail['estimated_ram_mb']:.1f} MB RAM"
                if detail.get("size_mb") is not None
                else "unknown download size"
            )
            confirmed = st.checkbox(
                f"I confirm downloading '{active_id}' ({sz_note}) and verifying architecture with trust_remote_code=False.",
                value=False,
                key=f"exp_confirm_dl_{active_id}",
            )

        c_dev, c_txt = st.columns([1.0, 2.8])
        dev_opts = ["cpu", "cuda"] if service.is_cuda_available() else ["cpu"]
        chosen_dev = c_dev.selectbox("Device", dev_opts, key=f"exp_dev_{active_id}")
        sample_prompt = c_txt.text_input(
            f"Controlled Test Input (max {HUB_EXPLORER_MAX_SAMPLE_CHARS} chars)",
            value=DEFAULT_CONTROLLED_PROMPTS.get(chosen_task, "My payment was charged twice."),
            max_chars=HUB_EXPLORER_MAX_SAMPLE_CHARS,
            key=f"exp_prompt_{active_id}",
        )

        btn_blocked = bool(detail.get("safety_block_reason")) or not confirmed
        b1, b2 = st.columns(2)
        if b1.button(
            "Check Task Compatibility",
            key=f"exp_compat_{active_id}",
            disabled=btn_blocked,
            width="stretch",
        ):
            try:
                with st.spinner(f"Probing compatibility for {active_id}..."):
                    compat = service.check_hub_model_compatibility(
                        model_id=active_id,
                        task=chosen_task,
                        device_preference=chosen_dev,
                        confirmed_download=confirmed,
                    )
                st.success(
                    f"Compatible with `{compat['task']}` on `{compat['device']}` "
                    f"(Load: {compat['load_time_ms']:.1f} ms · {compat['architecture_note']})."
                )
            except Exception as exc:
                st.error(f"Compatibility check failed: {exc}")

        if b2.button(
            "Run Controlled Inference Test →",
            key=f"exp_test_{active_id}",
            type="primary",
            disabled=btn_blocked,
            width="stretch",
        ):
            try:
                with st.spinner(f"Executing bounded inference on {active_id}..."):
                    test_res = service.run_hub_controlled_inference_test(
                        model_id=active_id,
                        task=chosen_task,
                        sample_text=sample_prompt,
                        device_preference=chosen_dev,
                        confirmed_download=confirmed,
                    )
                st.session_state[f"exp_test_res_{active_id}"] = test_res
            except Exception as exc:
                st.error(f"Controlled test failed: {exc}")

        last_test = st.session_state.get(f"exp_test_res_{active_id}")
        if last_test and last_test.get("model_id") == active_id:
            mem_info = (
                f"{last_test['weights_memory_mb']:.1f} MB"
                if last_test.get("weights_memory_mb") is not None
                else "n/a"
            )
            render_html(
                f"""
                <div class="saas-card saas-card--compact ui-subcard">
                    <div class="saas-label">Controlled Inference Output</div>
                    <div class="saas-value">{html.escape(last_test['summary'])}</div>
                    <div class="saas-meta">Device: <strong>{html.escape(last_test['device'])}</strong> &middot; Load: {last_test['load_time_ms']:.1f} ms &middot; Inference: {last_test['inference_time_ms']:.1f} ms &middot; Weights: {html.escape(mem_info)}</div>
                </div>
                """
            )
            if isinstance(last_test.get("preview"), list):
                st.dataframe(pd.DataFrame(last_test["preview"]), width="stretch", hide_index=True)
