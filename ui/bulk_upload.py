"""Bulk CSV Upload & Background Job Processing page."""

import html
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from config.settings import BULK_DEFAULT_BATCH_SIZE, BULK_MAX_BATCH_SIZE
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

SAMPLE_BULK_CSV = (
    "customer_message,customer_reference,ticket_reference,created_at\n"
    "\"My payment was deducted twice for the same order.\",CUST-1001,EXT-9001,2026-12-20 09:15:00\n"
    "\"Production is down during a complete outage and all data was wiped!\",CUST-1002,EXT-9002,2026-12-20 10:00:00\n"
    "\"My package has not arrived even though the estimated delivery date has passed.\",CUST-1003,EXT-9003,2026-12-20 11:30:00\n"
    "\"I forgot my password and cannot access my account.\",CUST-1004,EXT-9004,2026-12-20 12:00:00\n"
    "\"Can you share details about your standard return policy and pricing plans?\",CUST-1005,EXT-9005,2026-12-20 13:45:00\n"
)

_JOB_STATUS_TONES = {
    "Queued": "blue",
    "Running": "amber",
    "Completed": "green",
    "Failed": "red",
    "Cancelled": "gray",
}


def _build_bulk_dist_chart(df: pd.DataFrame, dim_col: str, bar_color: str) -> alt.Chart:
    """Build a compact horizontal distribution chart styled consistently with Overview."""
    sorted_order = df.sort_values("Tickets", ascending=False)[dim_col].tolist()
    chart = (
        alt.Chart(df)
        .mark_bar(height=16, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=bar_color)
        .encode(
            y=alt.Y(
                f"{dim_col}:N",
                sort=sorted_order,
                title=None,
                axis=alt.Axis(
                    labelLimit=115,
                    labelColor="#334155",
                    labelFontSize=11,
                    domain=False,
                    ticks=False,
                ),
            ),
            x=alt.X(
                "Tickets:Q",
                title=None,
                axis=alt.Axis(
                    tickMinStep=1,
                    format="d",
                    gridColor="#F1F5F9",
                    domainColor="#E2E8F0",
                    labelColor="#64748B",
                ),
            ),
            tooltip=[
                alt.Tooltip(f"{dim_col}:N"),
                alt.Tooltip("Tickets:Q", format="d"),
            ],
        )
    )
    return style_swapdel_chart(chart, height=165, right_pad=10)


def _render_paginated_bulk_rows(records: List[Dict[str, Any]], key_prefix: str) -> None:
    """Paginate large bulk processed-ticket tables (25 rows/page) to avoid large Arrow mounts."""
    total = len(records)
    if total <= 25:
        st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
        return
    page_size = 25
    total_pages = max(1, (total + page_size - 1) // page_size)
    page_key = f"{key_prefix}_page"
    page = min(max(1, int(st.session_state.get(page_key, 1))), total_pages)
    c_info, c_prev, c_next = st.columns([2.6, 0.8, 0.8], vertical_alignment="center")
    start = (page - 1) * page_size
    end = min(total, start + page_size)
    c_info.caption(f"Showing rows {start + 1}–{end} of {total} · Page {page}/{total_pages}")
    c_prev.button(
        "← Prev",
        key=f"{key_prefix}_prev",
        disabled=(page <= 1),
        on_click=lambda: st.session_state.__setitem__(page_key, page - 1),
        width="stretch",
    )
    c_next.button(
        "Next →",
        key=f"{key_prefix}_next",
        disabled=(page >= total_pages),
        on_click=lambda: st.session_state.__setitem__(page_key, page + 1),
        width="stretch",
    )
    st.dataframe(pd.DataFrame(records[start:end]), width="stretch", hide_index=True)


def _render_job_summary_block(service, job: Dict[str, Any], details: Dict[str, Any]) -> None:
    """Render live progress, controls, distributions, and downloadable CSV for one bulk job."""
    job_id = job["job_id"]
    status = job["status"]
    tone = _JOB_STATUS_TONES.get(status, "gray")
    total = int(job["total_rows"])
    processed = int(job["processed_count"])
    skipped = int(job["skipped_count"])
    failed = int(job["failed_count"])
    remaining = int(job["remaining_rows"])
    done_rows = min(total, processed + skipped + failed)
    frac = min(1.0, done_rows / max(1, total))

    err_line = (
        f'<div class="saas-meta" style="color:var(--danger-fg);margin-top:0.35rem;">'
        f'{html.escape(str(job["error_message"]))}</div>'
        if job.get("error_message")
        else ""
    )
    render_html(
        f"""
        <div class="saas-card saas-card--compact">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;">
                <div>
                    <div class="saas-label">Background Job</div>
                    <div class="saas-value">{html.escape(job_id)} &middot; {html.escape(job['filename'])}</div>
                    <div class="saas-meta">Batch size: {int(job['batch_size'])} &middot; Retry runs: {int(job.get('retry_count', 0))} &middot; Created: {html.escape(str(job.get('created_at') or '-'))}</div>
                    {err_line}
                </div>
                <div>{badge_html(status, tone)}</div>
            </div>
        </div>
        """
    )

    st.progress(
        frac,
        text=(
            f"{status}: {done_rows}/{total} accounted for "
            f"(Processed: {processed} · Failed: {failed} · Skipped: {skipped} · Remaining: {remaining})"
        ),
    )

    render_kpi_grid(
        [
            {
                "label": "Total Rows",
                "value": str(total),
                "meta": f"{remaining} remaining in queue",
                "tone_cls": "is-accent",
            },
            {
                "label": "Processed OK",
                "value": str(processed),
                "meta": f"{skipped} duplicate(s) skipped",
                "tone_cls": "is-ok" if processed > 0 else "",
            },
            {
                "label": "Failed Rows",
                "value": str(failed),
                "meta": "Isolated per row",
                "tone_cls": "is-danger" if failed > 0 else "is-ok",
            },
            {
                "label": "Avg Inference",
                "value": f"{float(job.get('avg_inference_ms') or 0.0):.1f} ms",
                "meta": f"State: {status}",
                "tone_cls": "is-accent",
            },
        ]
    )

    failed_records = details["failed_records"]
    cancelled_records = details["cancelled_records"]
    retryable = bool(
        status in ("Completed", "Failed", "Cancelled")
        and (failed_records or cancelled_records)
    )
    can_cancel = status in ("Queued", "Running")

    b1, b2, b3, b4 = st.columns([1.05, 1.25, 1.0, 1.35], vertical_alignment="center")
    with b1:
        if st.button(
            "Cancel Job",
            disabled=not can_cancel,
            key=f"bulk_cancel_{job_id}",
            width="stretch",
        ):
            service.cancel_bulk_job(job_id)
            st.rerun()
    with b2:
        if st.button(
            "Retry Failed Rows",
            disabled=not retryable,
            key=f"bulk_retry_{job_id}",
            width="stretch",
        ):
            try:
                service.retry_bulk_job_failed_rows(job_id)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not retry failed rows: {exc}")
    with b3:
        if st.button("Refresh Status", key=f"bulk_refresh_{job_id}", width="stretch"):
            st.rerun()
    with b4:
        processed_records = details["processed_records"]
        st.download_button(
            "Download CSV Results",
            data=(lambda jid=job_id: service.export_bulk_job_csv(jid))
            if processed_records
            else b"",
            file_name=f"swapdel_{job_id}_results.csv",
            mime="text/csv",
            type="primary",
            disabled=len(processed_records) == 0,
            key=f"bulk_export_{job_id}",
            width="stretch",
        )

    processed_records = details["processed_records"]
    if processed_records:
        render_section_header(
            "Distributions",
            f"Aggregated across {len(processed_records)} processed rows",
        )
        d1, d2, d3 = st.columns(3, gap="medium")
        with d1:
            with st.container(border=True):
                render_panel_header("Categories", "Predicted issue breakdown")
                cat_df = pd.DataFrame(
                    [{"Category": k, "Tickets": v} for k, v in details["category_distribution"].items()]
                )
                st.altair_chart(_build_bulk_dist_chart(cat_df, "Category", "#2563EB"), width="stretch", theme=None)
                st.dataframe(cat_df, width="stretch", hide_index=True, height=150)
        with d2:
            with st.container(border=True):
                render_panel_header("Departments", "Final routed queues")
                dept_df = pd.DataFrame(
                    [{"Department": k, "Tickets": v} for k, v in details["department_distribution"].items()]
                )
                st.altair_chart(_build_bulk_dist_chart(dept_df, "Department", "#0F172A"), width="stretch", theme=None)
                st.dataframe(dept_df, width="stretch", hide_index=True, height=150)
        with d3:
            with st.container(border=True):
                render_panel_header("Sentiment", "Polarity distribution")
                sent_df = pd.DataFrame(
                    [{"Sentiment": k, "Tickets": v} for k, v in details["sentiment_distribution"].items()]
                )
                st.altair_chart(_build_bulk_dist_chart(sent_df, "Sentiment", "#059669"), width="stretch", theme=None)
                st.dataframe(sent_df, width="stretch", hide_index=True, height=150)

        render_section_header("Processed Tickets", f"{len(processed_records)} rows saved")
        _render_paginated_bulk_rows(processed_records, key_prefix=f"bulk_proc_{job_id}")

    if failed_records:
        render_section_header("Failed Records (Retryable)", f"{len(failed_records)} row(s) failed")
        st.dataframe(pd.DataFrame(failed_records), width="stretch", hide_index=True)

    skipped_records = details["skipped_records"]
    if skipped_records:
        render_section_header("Skipped Duplicate Retries", f"{len(skipped_records)} duplicate row(s)")
        st.dataframe(pd.DataFrame(skipped_records), width="stretch", hide_index=True)

    if cancelled_records:
        st.info(
            f"{len(cancelled_records)} remaining row(s) were stopped safely on cancellation and can be resumed with Retry Failed Rows."
        )


@st.fragment(run_every="2s")
def _render_live_job_fragment(service, job_id: str) -> None:
    """Auto-refreshing monitor fragment active only while a job is Queued or Running."""
    details = service.get_bulk_job_details(job_id)
    if not details:
        return
    job = details["job"]
    _render_job_summary_block(service, job, details)
    if job["status"] not in ("Queued", "Running"):
        st.rerun()


def render() -> None:
    """Render the Bulk Ticket Processing workspace."""
    service = get_ticket_service()

    render_page_header(
        "Bulk Upload",
        "Upload a support CSV file to classify, score sentiment & urgency, apply business rules, and route tickets in batches.",
        eyebrow="Batch Ticket Processing",
    )

    col_up, col_cfg = st.columns([1.5, 1], gap="medium")
    with col_up:
        with st.container(border=True):
            render_panel_header("1. Upload Support CSV", "Requires customer_message; optional reference & timestamp columns")
            uploaded = st.file_uploader(
                "Choose a CSV file (`customer_message` required; `customer_reference`, `ticket_reference`, `created_at` optional)",
                type=["csv"],
                key="bulk_csv_uploader",
            )
            st.download_button(
                "Download Sample CSV Template",
                data=lambda: SAMPLE_BULK_CSV.encode("utf-8"),
                file_name="swapdel_bulk_template.csv",
                mime="text/csv",
                key="bulk_sample_dl",
                width="stretch",
            )

    with col_cfg:
        with st.container(border=True):
            render_panel_header("2. Batch Settings", "Configure transaction size, translation & routing strategy")
            batch_size = int(
                st.number_input(
                    "Batch Size (rows per DB transaction)",
                    min_value=1,
                    max_value=BULK_MAX_BATCH_SIZE,
                    value=BULK_DEFAULT_BATCH_SIZE,
                    step=5,
                    key="bulk_batch_size",
                )
            )
            translate_opt = st.checkbox(
                "Translate HI/MR -> EN (optional agent aid)",
                value=False,
                key="bulk_translate_opt",
            )
            bulk_strategy = render_routing_strategy_selector(service, "bulk")
            st.caption(
                "Models stay cached across rows and uploads. Duplicate retries are skipped safely using row hashes."
            )

    spec = None
    raw_bytes = b""
    if uploaded is not None:
        import hashlib

        raw_bytes = uploaded.getvalue()
        csv_sig = (
            uploaded.name,
            len(raw_bytes),
            hashlib.sha256(raw_bytes).hexdigest(),
        )
        try:
            cached_csv = st.session_state.get("_bulk_csv_spec_cache")
            if cached_csv and cached_csv.get("sig") == csv_sig:
                spec = cached_csv["spec"]
            else:
                spec = service.inspect_bulk_csv(uploaded.name, raw_bytes)
                st.session_state["_bulk_csv_spec_cache"] = {"sig": csv_sig, "spec": spec}
            ref_info = ", ".join(
                name
                for name, present in [
                    ("customer_reference", spec.customer_ref_col),
                    ("ticket_reference", spec.ticket_ref_col),
                    ("created_at", spec.created_at_col),
                ]
                if present
            ) or "None detected"
            render_html(
                f"""
                <div class="saas-card saas-card--compact">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div>
                            <strong>{html.escape(spec.filename)}</strong>
                            <span class="saas-meta" style="margin-left:0.6rem;">
                                {spec.total_rows} row(s) · Message col: <code>{html.escape(spec.message_col)}</code> · Optional cols: {html.escape(ref_info)}
                            </span>
                        </div>
                        <span class="pill pill-blue">Ready to Process</span>
                    </div>
                </div>
                """
            )
            prev_exp = st.expander(
                "Preview first CSV rows",
                expanded=False,
                key="bulk_csv_preview_exp",
                on_change="rerun",
            )
            if prev_exp.open:
                with prev_exp:
                    st.dataframe(pd.DataFrame(spec.preview_rows), width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"CSV validation failed: {exc}")

    start_clicked = st.button(
        "Queue Background Job →",
        type="primary",
        disabled=spec is None,
        key="bulk_process_btn",
    )

    if start_clicked and spec is not None and uploaded is not None:
        try:
            queued_job = service.submit_bulk_job(
                filename=uploaded.name,
                raw_bytes=raw_bytes,
                batch_size=batch_size,
                translate_to_english=translate_opt,
                routing_strategy=bulk_strategy,
            )
            st.session_state["active_bulk_job_id"] = queued_job["job_id"]
            st.success(
                f"Background job `{queued_job['job_id']}` queued ({queued_job['total_rows']} rows). "
                "You can keep navigating while worker threads process cached model batches."
            )
        except Exception as exc:
            st.error(f"Could not queue background job: {exc}")

    jobs: List[Dict[str, Any]] = service.list_bulk_jobs(limit=25)
    if jobs:
        render_section_header(
            "Background Job Monitor",
            "Live job status, KPIs, distributions, and CSV exports",
        )
        job_ids = [j["job_id"] for j in jobs]
        job_map = {j["job_id"]: j for j in jobs}
        preferred = st.session_state.get("active_bulk_job_id")
        default_idx = job_ids.index(preferred) if preferred in job_ids else 0

        selected_job_id = st.selectbox(
            "Inspect Background Job",
            options=job_ids,
            index=default_idx,
            format_func=lambda jid: (
                f"{jid} · {job_map[jid]['filename']} · {job_map[jid]['status']} "
                f"({job_map[jid]['processed_count']}/{job_map[jid]['total_rows']})"
            ),
            key="bulk_selected_job_id",
        )
        st.session_state["active_bulk_job_id"] = selected_job_id
        selected_details = service.get_bulk_job_details(selected_job_id)
        if selected_details:
            if selected_details["job"]["status"] in ("Queued", "Running"):
                _render_live_job_fragment(service, selected_job_id)
            else:
                _render_job_summary_block(service, selected_details["job"], selected_details)

        render_section_header("Background Job History", f"Latest {len(jobs)} jobs")
        hist_df = pd.DataFrame(jobs)[
            [
                "job_id",
                "filename",
                "status",
                "total_rows",
                "processed_count",
                "skipped_count",
                "failed_count",
                "remaining_rows",
                "retry_count",
                "avg_inference_ms",
                "created_at",
                "completed_at",
            ]
        ].rename(
            columns={
                "job_id": "Job ID",
                "filename": "File",
                "status": "State",
                "total_rows": "Rows",
                "processed_count": "Processed",
                "skipped_count": "Skipped",
                "failed_count": "Failed",
                "remaining_rows": "Remaining",
                "retry_count": "Retries",
                "avg_inference_ms": "Avg Inf (ms)",
                "created_at": "Created",
                "completed_at": "Completed",
            }
        )
        st.dataframe(hist_df, width="stretch", hide_index=True)
    elif uploaded is None:
        render_empty_state(
            "No background bulk jobs yet",
            "Upload a .csv file (or download the sample template above) to queue a non-blocking ticket routing job.",
        )
