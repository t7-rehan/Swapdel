"""Model Registry page: manage cached Hugging Face models, revisions, version history, and promotion."""

import html

import pandas as pd
import streamlit as st

from ui.components import badge_html, get_ticket_service, render_html, render_page_header
from ui.model_explorer import render_explorer_section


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
    if sv1.button(
        "Installed Registry & Versions",
        key="reg_subview_installed",
        type="primary" if subview == "Installed Registry & Versions" else "secondary",
        width="stretch",
    ):
        st.session_state["registry_subview"] = "Installed Registry & Versions"
        st.rerun()
    if sv2.button(
        "Hugging Face Model Explorer",
        key="reg_subview_explorer",
        type="primary" if subview == "Hugging Face Model Explorer" else "secondary",
        width="stretch",
    ):
        st.session_state["registry_subview"] = "Hugging Face Model Explorer"
        st.rerun()

    if subview == "Hugging Face Model Explorer":
        render_explorer_section(service)
        return

    models = service.get_registered_models(include_experimental=False)
    for row_start in range(0, len(models), 2):
        row_models = models[row_start : row_start + 2]
        cols = st.columns(2)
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
                        <div class="saas-flex-between" style="margin-bottom:0.45rem;">
                            <span class="saas-label" style="margin:0;">Model {idx} &middot; {html.escape(model['task'])}</span>
                            <div class="saas-badge-row">{status_pill} {device_pill}</div>
                        </div>
                        <div class="saas-value">{html.escape(model['display_name'])}</div>
                        <div class="saas-meta"><code>{html.escape(model['model_id'])}</code></div>
                        <div class="saas-meta">
                            Version: <strong>{html.escape(str(model.get('version_label') or 'v1.0'))}</strong> &middot;
                            Ref: <code>{html.escape(str(model.get('requested_revision') or 'main'))}</code> &middot;
                            SHA: <code>{html.escape(str(model.get('resolved_revision') or 'unpinned')[:12])}</code>
                        </div>
                        <p class="registry-desc">
                            {html.escape(model['description'])}
                        </p>
                        <div class="saas-card-footer" style="margin-bottom:0.75rem;">
                            <span class="saas-meta" style="margin:0;">Init time: <strong>{html.escape(load_str)}</strong></span>
                            <a href="{html.escape(model['hf_url'])}" target="_blank" class="saas-link">Hugging Face &nearr;</a>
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

    st.markdown('<div class="section-kicker">Registry Controls</div>', unsafe_allow_html=True)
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

    st.markdown('<div class="section-kicker">Model Version Registry &amp; Historical Audit</div>', unsafe_allow_html=True)
    versions = service.list_model_versions()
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
                st.markdown("**Pending Candidate Promotion Gate (Manual Approval Required)**")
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

                p_c1, p_c2 = st.columns(2)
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
