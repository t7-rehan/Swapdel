"""Swapdel Streamlit application entrypoint."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ui import (
    bulk_upload,
    dashboard,
    knowledge_base_page,
    model_lab,
    model_monitor,
    model_registry_page,
    new_ticket,
    playground,
    ticket_queue,
)
from ui.components import NAV_PAGES, render_navigation
from ui.styles import SWAPDEL_CSS

st.set_page_config(
    page_title="swapdel. — Every customer message. Routed intelligently.",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(SWAPDEL_CSS, unsafe_allow_html=True)

PAGE_RENDERERS = {
    "Overview": dashboard.render,
    "New Ticket": new_ticket.render,
    "Bulk Upload": bulk_upload.render,
    "Ticket Queue": ticket_queue.render,
    "Knowledge Base": knowledge_base_page.render,
    "Model Registry": model_registry_page.render,
    "Model Monitor": model_monitor.render,
    "Model Lab": model_lab.render,
    "Model Playground": playground.render,
}

active_page = st.session_state.get("active_page", "Overview")
if active_page not in NAV_PAGES:
    active_page = "Overview"

render_navigation(active_page)
stage_slug = active_page.lower().replace(" ", "_")
with st.container(key=f"page_stage_{stage_slug}"):
    PAGE_RENDERERS[active_page]()
