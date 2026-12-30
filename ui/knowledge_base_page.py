"""Knowledge Base management page: upload TXT/Markdown/CSV FAQs, inspect, delete, and re-index."""

import html

import pandas as pd
import streamlit as st

from config.settings import ALL_CATEGORIES, EMBEDDING_MODEL_ID, EMBEDDING_MODEL_VERSION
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


@st.fragment
def _render_kb_library_fragment(service, docs: list, can_edit: bool, active_token: str | None) -> None:
    """Fragment-isolated KB search, filter, preview, and lazy content viewer."""
    kf1, kf2 = st.columns([2, 1], vertical_alignment="bottom")
    kb_search = kf1.text_input(
        "Search Knowledge Base",
        placeholder="Filter by title or source filename...",
        key="kb_doc_search",
    )
    kb_cat_filter = kf2.selectbox(
        "Category",
        ["All"] + ALL_CATEGORIES,
        key="kb_doc_cat_filter",
    )
    filtered_docs = docs
    if kb_search and kb_search.strip():
        needle = kb_search.strip().lower()
        filtered_docs = [
            d
            for d in filtered_docs
            if needle in str(d.get("title", "")).lower()
            or needle in str(d.get("source_filename", "")).lower()
        ]
    if kb_cat_filter != "All":
        filtered_docs = [
            d for d in filtered_docs if d.get("category") == kb_cat_filter
        ]

    if not filtered_docs:
        render_empty_state(
            "No matching documents",
            "Adjust the Knowledge Base search query or category filter above.",
            compact=True,
        )
        return

    df = pd.DataFrame(filtered_docs)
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
    st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        column_config={
            "ID": st.column_config.NumberColumn(width="small"),
            "Title": st.column_config.TextColumn(width="large"),
            "Excerpts": st.column_config.NumberColumn(width="small"),
        },
    )

    doc_map = {int(d["id"]): d for d in filtered_docs}
    doc_ids = list(doc_map.keys())
    doc_titles = {did: f"#{did} — {d['title']} ({d['source_filename']})" for did, d in doc_map.items()}
    sel_c1, sel_c2 = st.columns([3.2, 1], vertical_alignment="bottom")
    selected_doc_id = sel_c1.selectbox(
        "Inspect or Delete Document",
        doc_ids,
        format_func=lambda did: doc_titles[did],
        key="kb_inspect_select",
    )

    doc_meta = doc_map.get(int(selected_doc_id))
    if sel_c2.button(
        "Delete Document",
        type="secondary",
        disabled=(not can_edit or doc_meta is None),
        width="stretch",
        key=f"kb_del_{selected_doc_id}",
    ):
        service.delete_kb_document(
            selected_doc_id, is_authorized=can_edit, auth_token=active_token
        )
        st.session_state["kb_flash"] = (
            f"Deleted KB Document #{selected_doc_id} ('{doc_meta['title']}')."
        )
        st.rerun()

    if doc_meta:
        render_html(
            f"""
            <div class="saas-card saas-card--compact">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;">
                    <div>
                        <span class="saas-label">Document #{int(doc_meta['id'])}</span>
                        <div class="saas-value">{html.escape(doc_meta['title'])}</div>
                        <div class="saas-meta">Source: <code>{html.escape(doc_meta['source_filename'])}</code></div>
                    </div>
                    <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                        {badge_html(doc_meta['category'], 'blue')}
                        {badge_html(str(doc_meta.get('file_type') or 'txt').upper(), 'gray')}
                        {badge_html(f"{int(doc_meta.get('chunk_count') or 0)} excerpts", 'gray')}
                    </div>
                </div>
            </div>
            """
        )
        content_exp = st.expander(
            "View Document Content",
            expanded=False,
            key=f"kb_view_exp_{selected_doc_id}",
            on_change="rerun",
        )
        if content_exp.open:
            with content_exp:
                full_doc = service.get_kb_document(selected_doc_id)
                st.text(full_doc["raw_content"] if full_doc else "")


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
            render_panel_header(
                "Knowledge Base Admin Authentication",
                "Required before uploading, deleting, or re-indexing KB documents",
            )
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

    render_section_header("Knowledge Base Status", f"Model: {EMBEDDING_MODEL_ID}")
    render_kpi_grid(
        [
            {
                "label": "Indexed Documents",
                "value": str(len(docs)),
                "meta": "Stored in SQLite",
                "tone_cls": "is-accent",
            },
            {
                "label": "Searchable Excerpts",
                "value": str(total_chunks),
                "meta": "Embedded KB chunks",
                "tone_cls": "is-ok" if total_chunks > 0 else "",
            },
            {
                "label": "Index Version",
                "value": f"v{EMBEDDING_MODEL_VERSION}",
                "meta": EMBEDDING_MODEL_ID.split("/")[-1],
                "tone_cls": "is-accent",
            },
            {
                "label": "Needs Re-Index",
                "value": str(stale_docs),
                "meta": "Model/version mismatch",
                "tone_cls": "is-warn" if stale_docs > 0 else "is-ok",
                "badge_html": badge_html("Action needed", "amber") if stale_docs > 0 else badge_html("Synced", "green"),
            },
        ]
    )

    render_section_header("Document Ingestion & Maintenance", "Upload FAQs/docs or rebuild embeddings")
    col_up, col_ops = st.columns([1.4, 1], gap="medium")
    with col_up:
        with st.container(border=True):
            render_panel_header(
                "Upload Knowledge Base Document",
                "Supports TXT, Markdown, and CSV FAQ files",
            )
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
            render_panel_header(
                "Index Maintenance & Quick Seed",
                f"Active vector model: {EMBEDDING_MODEL_ID.split('/')[-1]} ({EMBEDDING_MODEL_VERSION})",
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

    render_section_header(
        "Indexed Knowledge Base Documents",
        f"{len(docs)} document(s) total",
    )
    if not docs:
        render_empty_state(
            "No documents indexed yet",
            "Upload a .txt, .md, or .csv FAQ file above (or load the sample support KB) to enable solution suggestions.",
        )
        return

    _render_kb_library_fragment(service, docs, can_edit, active_token)
