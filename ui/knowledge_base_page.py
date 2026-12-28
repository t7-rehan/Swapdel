"""Knowledge Base management page: upload TXT/Markdown/CSV FAQs, inspect, delete, and re-index."""

import pandas as pd
import streamlit as st

from config.settings import ALL_CATEGORIES, EMBEDDING_MODEL_ID, EMBEDDING_MODEL_VERSION
from ui.components import get_ticket_service, render_html, render_metric_strip, render_page_header


def render() -> None:
    """Render the Knowledge Base management page."""
    service = get_ticket_service()

    render_page_header(
        "Knowledge Base",
        "Upload support documentation (TXT, Markdown, CSV FAQs), manage indexed excerpts, and keep embeddings fresh.",
        eyebrow="Knowledge Retrieval",
    )

    if flash := st.session_state.pop("kb_flash", None):
        st.success(flash)

    kb_token = st.session_state.get("kb_admin_token", "")
    sec = service.get_kb_security_status(auth_token=kb_token)

    if sec["auth_configured"]:
        with st.container(border=True):
            st.markdown("**Knowledge Base Admin Authentication**")
            c_key, c_btn = st.columns([3, 1], vertical_alignment="bottom")
            entered = c_key.text_input(
                "KB Admin Key (`SWAPDEL_KB_ADMIN_KEY`)",
                value=kb_token,
                type="password",
                placeholder="Enter KB admin credential...",
                key="kb_admin_key_input",
            )
            if sec["authenticated"]:
                if c_btn.button("Lock Session", type="secondary", width="stretch", key="kb_lock_btn"):
                    st.session_state["kb_admin_token"] = ""
                    st.rerun()
                st.success("Authenticated via `SWAPDEL_KB_ADMIN_KEY`. Write actions unlocked for this session.")
            else:
                if c_btn.button("Authenticate", type="primary", width="stretch", key="kb_auth_btn"):
                    if service.get_kb_security_status(auth_token=entered)["authenticated"]:
                        st.session_state["kb_admin_token"] = entered
                        st.rerun()
                    else:
                        st.error("Invalid KB admin key.")
                st.info("Read-only mode active until a valid `SWAPDEL_KB_ADMIN_KEY` credential is entered.")
    elif sec["is_public"]:
        st.error(
            "Hosted/public deployment detected without `SWAPDEL_KB_ADMIN_KEY` configured. "
            "Knowledge Base uploads, deletions, and re-indexing are disabled (fail-closed)."
        )
    else:
        st.warning(
            "**Local-Only Development Mode:** `SWAPDEL_KB_ADMIN_KEY` is not configured. "
            "Edits are permitted locally on this workstation without authentication. Set `SWAPDEL_KB_ADMIN_KEY` "
            "(or `SWAPDEL_DEPLOYMENT_ENV=production`) before exposing this workspace on any network."
        )

    can_edit = sec["can_edit"]
    active_token = st.session_state.get("kb_admin_token") if sec["auth_configured"] else None

    docs = service.list_kb_documents()
    total_chunks = sum(int(d.get("chunk_count") or 0) for d in docs)
    stale_docs = sum(
        1
        for d in docs
        if d.get("model_id") != EMBEDDING_MODEL_ID
        or d.get("model_version") != EMBEDDING_MODEL_VERSION
    )

    render_metric_strip(
        [
            {"label": "Indexed Documents", "value": str(len(docs)), "meta": "Stored in SQLite"},
            {"label": "Searchable Excerpts", "value": str(total_chunks), "meta": "Embedded KB chunks"},
            {
                "label": "Embedding Model",
                "value": EMBEDDING_MODEL_ID.split("/")[-1],
                "meta": f"Version {EMBEDDING_MODEL_VERSION}",
            },
            {
                "label": "Needs Re-Index",
                "value": str(stale_docs),
                "meta": "Model/version mismatch",
            },
        ]
    )

    col_up, col_ops = st.columns([1.4, 1])
    with col_up:
        with st.container(border=True):
            st.markdown("**Upload Knowledge Base Document**")
            uploaded = st.file_uploader(
                "Choose TXT, Markdown, or CSV FAQ file",
                type=["txt", "md", "markdown", "csv"],
                disabled=not can_edit,
                key="kb_file_uploader",
            )
            upload_cat = st.selectbox(
                "Default Category (used for TXT/MD or CSV rows without category)",
                ALL_CATEGORIES,
                index=ALL_CATEGORIES.index("General Inquiry"),
                disabled=not can_edit,
                key="kb_upload_category",
            )

            if st.button(
                "Upload & Index Document",
                type="primary",
                disabled=(not can_edit or uploaded is None),
                width="stretch",
                key="kb_upload_btn",
            ):
                try:
                    with st.spinner(f"Parsing and embedding {uploaded.name}..."):
                        doc_ids = service.upload_kb_document(
                            filename=uploaded.name,
                            raw_bytes=uploaded.getvalue(),
                            default_category=upload_cat,
                            is_authorized=can_edit,
                            auth_token=active_token,
                        )
                    st.session_state["kb_flash"] = (
                        f"Indexed {len(doc_ids)} document(s) from '{uploaded.name}'."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

    with col_ops:
        with st.container(border=True):
            st.markdown("**Index Maintenance & Quick Seed**")
            st.caption(
                f"Active index uses `{EMBEDDING_MODEL_ID}` ({EMBEDDING_MODEL_VERSION}). Re-indexing regenerates all chunk vectors."
            )
            if st.button(
                "Re-index All Documents",
                type="secondary",
                disabled=(not can_edit or not docs),
                width="stretch",
                key="kb_reindex_btn",
            ):
                try:
                    with st.spinner("Regenerating all Knowledge Base embeddings..."):
                        count = service.reindex_kb(
                            is_authorized=can_edit, auth_token=active_token
                        )
                    st.session_state["kb_flash"] = f"Re-indexed {count} document(s)."
                    st.rerun()
                except Exception as exc:
                    st.error(f"Re-index failed: {exc}")

            st.markdown('<div class="composer-divider"></div>', unsafe_allow_html=True)
            if st.button(
                "Load Sample Support KB (6 FAQs)",
                type="secondary",
                disabled=not can_edit,
                width="stretch",
                key="kb_seed_sample_btn",
            ):
                try:
                    with st.spinner("Indexing sample support FAQs..."):
                        ids = service.seed_sample_kb(
                            is_authorized=can_edit, auth_token=active_token
                        )
                    st.session_state["kb_flash"] = (
                        f"Indexed {len(ids)} sample FAQ document(s) for testing."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load sample KB: {exc}")

    st.markdown('<div class="section-kicker">Indexed Knowledge Base Documents</div>', unsafe_allow_html=True)
    if not docs:
        render_html(
            """
            <div class="empty-state">
                <h4>No documents indexed yet</h4>
                <p>Upload a <code>.txt</code>, <code>.md</code>, or <code>.csv</code> FAQ file above (or load the sample support KB) to enable solution suggestions.</p>
            </div>
            """
        )
        return

    df = pd.DataFrame(docs)
    table_df = df[
        ["id", "title", "category", "source_filename", "file_type", "chunk_count", "model_version", "updated_at"]
    ].rename(
        columns={
            "id": "ID",
            "title": "Title",
            "category": "Category",
            "source_filename": "Source File",
            "file_type": "Type",
            "chunk_count": "Excerpts",
            "model_version": "Emb Ver",
            "updated_at": "Updated",
        }
    )
    st.dataframe(table_df, width="stretch", hide_index=True)

    doc_ids = [int(d["id"]) for d in docs]
    doc_titles = {int(d["id"]): f"#{d['id']} — {d['title']} ({d['source_filename']})" for d in docs}
    selected_doc_id = st.selectbox(
        "Inspect or Delete Document",
        doc_ids,
        format_func=lambda did: doc_titles[did],
        key="kb_inspect_select",
    )

    doc = service.get_kb_document(selected_doc_id)
    if doc:
        c_view, c_del = st.columns([3.5, 1])
        with c_view:
            with st.expander("View Document Content"):
                st.text(doc["raw_content"])
        with c_del:
            if st.button(
                "Delete Document",
                type="secondary",
                disabled=not can_edit,
                width="stretch",
                key=f"kb_del_{selected_doc_id}",
            ):
                service.delete_kb_document(
                    selected_doc_id, is_authorized=can_edit, auth_token=active_token
                )
                st.session_state["kb_flash"] = (
                    f"Deleted KB Document #{selected_doc_id} ('{doc['title']}')."
                )
                st.rerun()
