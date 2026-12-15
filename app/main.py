"""Streamlit entrypoint for Swapdel."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.pages import model_monitor, model_registry, new_ticket, overview, ticket_queue
from app.styles import CUSTOM_CSS

st.set_page_config(
    page_title="Swapdel — Intelligent Ticket Routing",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGES = {
    "Overview": overview.render,
    "New Ticket": new_ticket.render,
    "Ticket Queue": ticket_queue.render,
    "Model Registry": model_registry.render,
    "Model Monitor": model_monitor.render,
}

with st.sidebar:
    st.markdown("### ⚡ Swapdel")
    st.caption("Every customer message. Routed intelligently.")
    st.divider()
    default_idx = list(PAGES.keys()).index(st.session_state.get("nav_page", "New Ticket"))
    selected = st.radio("Navigation", list(PAGES.keys()), index=default_idx, label_visibility="collapsed")
    st.session_state["nav_page"] = selected

PAGES[selected]()
