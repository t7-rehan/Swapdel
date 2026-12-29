"""Model Registry page: manage cached Hugging Face models, revisions, version history, and promotion."""

import html

import pandas as pd
import streamlit as st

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
from ui.model_explorer import render_explorer_section


def _set_registry_subview(subview: str) -> None:
    st.session_state["registry_subview"] = subview


def render() -> None:
    """Render the Model Registry page with Installed Models and Hugging Face Explorer."""
    service = get_ticket_service()

    render_page_header(
        "Model Registry",
        "Inspect active pipelines, manage candidate promotions, and safely discover public Hugging Face Hub models.",
        eyebrow="Infrastructure & Discovery",
    )

    if flash := st.session_state.pop("registry_flash", None):
        st.success(flash)

    subview = st.session_state.get("registry_subview", "Installed Registry & Versions")
    sv1, sv2, _ = st.columns([1.4, 1.4, 2.2])
    sv1.button(
        "Installed Registry & Versions",
        key="reg_subview_installed",
        type="primary" if subview == "Installed Registry & Versions" else "secondary",
        on_click=_set_registry_subview,
        args=("Installed Registry & Versions",),
        width="stretch",
    )
    sv2.button(
        "Hugging Face Model Explorer",
        key="reg_subview_explorer",
        type="primary" if subview == "Hugging Face Model Explorer" else "secondary",
        on_click=_set_registry_subview,
        args=("Hugging Face Model Explorer",),
        width="stretch",
    )

    if subview == "Hugging Face Model Explorer":
        render_explorer_section(service)
        return

    models = service.get_registered_models(include_experimental=False)
    versions = service.list_model_versions()
    loaded_count = sum(1 for m in models if m["status"] == "Loaded")
    pending_candidates = [v for v in versions if v["status"] == "CANDIDATE"]

    render_section_header(
        "Production Model Slots",
        f"{len(models)} registered models · {loaded_count} cached in memory",
    )
    render_kpi_grid(
        [
            {
                "label": "Registered Models",
                "value": str(len(models)),
                "meta": "Active & fallback pipelines",
                "tone_cls": "is-accent",
            },
            {
                "label": "Loaded in RAM",
                "value": str(loaded_count),
                "meta": "Lazy-loaded & cached",
                "tone_cls": "is-ok" if loaded_count > 0 else "",
            },
            {
                "label": "Tracked Versions",
                "value": str(len(versions)),
                "meta": "Immutable SHA & config hashes",
                "tone_cls": "is-accent",
            },
            {
                "label": "Pending Gate",
                "value": str(len(pending_candidates)),
                "meta": "Manual promotion approval",
                "tone_cls": "is-warn" if pending_candidates else "is-ok",
            },
        ]
    )

    for row_start in range(0, len(models), 2):
        row_models = models[row_start : row_start + 2]
        cols = st.columns(2, gap="medium")
        for offset, (col, model) in enumerate(zip(cols, row_models)):
            idx = row_start + offset + 1
            is_loaded = model["status"] == "Loaded"
            status_pill = badge_html(model["status"], "green" if is_loaded else "gray")
            device_pill = badge_html(model["device"], "blue" if is_loaded else "gray")
            load_str = (
                f"{model['load_time_ms']:.1f} ms"
                if model["load_time_ms"] is not None
                else "Unloaded"
            )

            with col:
                with st.container(border=True):
                    render_html(
                        f"""
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.5rem;">
                            <span class="saas-label" style="margin:0;">Model {idx} &middot; {html.escape(model['task'])}</span>
                            <div style="display:flex; gap:0.35rem;">{status_pill} {device_pill}</div>
                        </div>
                        <div class="saas-value">{html.escape(model['display_name'])}</div>
                        <div class="saas-meta" style="margin-top:0.35rem;"><code>{html.escape(model['model_id'])}</code></div>
                        <div class="saas-meta" style="margin-top:0.25rem;">
                            Version: <strong>{html.escape(str(model.get('version_label') or 'v1.0'))}</strong> &middot;
                            Ref: <code>{html.escape(str(model.get('requested_revision') or 'main'))}</code> &middot;
                            SHA: <code>{html.escape(str(model.get('resolved_revision') or 'unpinned')[:12])}</code>
                        </div>
                        <p style="color:var(--text-secondary); font-size:0.86rem; line-height:1.52; margin:0.65rem 0 0.75rem 0;">
                            {html.escape(model['description'])}
                        </p>
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; padding-top:0.65rem; border-top:1px solid var(--border-hairline); margin-bottom:0.8rem;">
                            <span class="saas-meta" style="margin:0;">Init time: <strong>{html.escape(load_str)}</strong></span>
                            <a href="{html.escape(model['hf_url'])}" target="_blank" style="font-size:0.82rem; font-weight:600; color:var(--accent); text-decoration:none;">Hugging Face &nearr;</a>
                        </div>
                        """
                    )

                    b1, b2 = st.columns(2)
                    if b1.button(
                        "Loaded" if is_loaded else "Load Model",
                        key=f"load_{model['key']}",
                        type="primary" if not is_loaded else "secondary",
                        disabled=is_loaded,
                        width="stretch",
                    ):
                        try:
                            with st.spinner(f"Loading {model['model_id']}..."):
                                service.load_registered_model(model["key"])
                            st.session_state["registry_flash"] = f"{model['display_name']} loaded."
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to load model: {exc}")

                    if b2.button(
                        "Unload",
                        key=f"unload_{model['key']}",
                        disabled=not is_loaded,
                        width="stretch",
                    ):
                        service.unload_registered_model(model["key"])
                        st.session_state["registry_flash"] = f"{model['display_name']} unloaded."
                        st.rerun()

    render_section_header("Registry Controls", "Pre-warm pipelines or evict cached instances")
    c1, c2, _ = st.columns([1.3, 1.3, 3.4])
    if c1.button("Warm Up All Models", type="primary", width="stretch"):
        try:
            with st.spinner("Initializing Hugging Face pipelines..."):
                for model in models:
                    service.load_registered_model(model["key"])
            st.session_state["registry_flash"] = "All registered models are loaded and cached."
            st.rerun()
        except Exception as exc:
            st.error(f"Warm-up failed: {exc}")

    if c2.button("Clear All Caches", width="stretch"):
        service.clear_model_cache()
        st.session_state["registry_flash"] = "All cached models unloaded."
        st.rerun()

    render_section_header(
        "Model Version Registry & Historical Audit",
        "Immutable revisions, configuration hashes, and promotion history",
    )
    if not versions:
        render_empty_state(
            "No model versions logged yet",
            "Initialize or promote a model candidate to inspect immutable revision history.",
        )
        return
    if versions:
        v_df = pd.DataFrame(versions)[
            [
                "id",
                "model_key",
                "version_label",
                "model_id",
                "requested_revision",
                "resolved_revision",
                "config_hash",
                "status",
                "approved_by",
                "activated_at",
                "retired_at",
            ]
        ].rename(
            columns={
                "id": "Ver ID",
                "model_key": "Slot",
                "version_label": "Version",
                "model_id": "Model ID",
                "requested_revision": "Ref",
                "resolved_revision": "Immutable Revision",
                "config_hash": "Config Hash",
                "status": "Status",
                "approved_by": "Approved By",
                "activated_at": "Activated",
                "retired_at": "Retired",
            }
        )
        v_df["Immutable Revision"] = v_df["Immutable Revision"].map(
            lambda s: str(s)[:12] if s else "—"
        )
        v_df["Config Hash"] = v_df["Config Hash"].map(lambda s: str(s)[:12] if s else "—")
        st.dataframe(v_df, width="stretch", hide_index=True)

        candidates = [v for v in versions if v["status"] == "CANDIDATE"]
        if candidates:
            with st.container(border=True):
                render_panel_header(
                    "Pending Candidate Promotion Gate",
                    "Manual human approval is required before replacing active production models",
                )
                cand_opts = {int(c["id"]): c for c in candidates}
                sel_id = st.selectbox(
                    "Select Candidate Version",
                    list(cand_opts.keys()),
                    format_func=lambda vid: (
                        f"#{vid} — {cand_opts[vid]['model_key']} · {cand_opts[vid]['version_label']} "
                        f"({cand_opts[vid]['model_id']})"
                    ),
                    key="reg_cand_select",
                )
                sel_cand = cand_opts[sel_id]
                rep = (
                    service.get_regression_report(int(sel_cand["regression_report_id"]))
                    if sel_cand.get("regression_report_id")
                    else None
                )
                has_reg = bool(rep and int(rep.get("has_regression") or 0) == 1)
                if has_reg:
                    st.warning(
                        f"Linked regression report #{rep['id']} detected worse Macro F1/Accuracy/Latency "
                        f"(Macro F1 delta: {rep['macro_f1_delta']:+.4f}, Accuracy delta: {rep['accuracy_delta']:+.4f})."
                    )

                p_c1, p_c2 = st.columns(2, vertical_alignment="bottom")
                approver_name = p_c1.text_input("Approver Name", key="reg_approver")
                approval_note = p_c2.text_input("Approval / Rejection Note", key="reg_note")
                ack_reg = (
                    st.checkbox(
                        "I acknowledge the regression warning and intentionally approve promotion",
                        key="reg_ack_warn",
                    )
                    if has_reg
                    else True
                )
                btn_p, btn_r = st.columns(2)
                if btn_p.button("Approve & Promote to Active", type="primary", width="stretch", key="reg_promote_btn"):
                    try:
                        promoted = service.approve_and_promote_version(
                            version_id=sel_id,
                            approver=approver_name,
                            approval_note=approval_note,
                            approved=True,
                            acknowledge_regression=ack_reg,
                        )
                        st.session_state["registry_flash"] = (
                            f"Promoted version #{sel_id} ({promoted['version_label']}) to ACTIVE for '{promoted['model_key']}'."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Promotion blocked: {exc}")
                if btn_r.button("Reject Candidate", type="secondary", width="stretch", key="reg_reject_btn"):
                    try:
                        service.reject_candidate_version(sel_id, approver_name or "reviewer", approval_note)
                        st.session_state["registry_flash"] = f"Candidate #{sel_id} marked REJECTED."
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Rejection failed: {exc}")
