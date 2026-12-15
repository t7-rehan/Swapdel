"""Model Registry page for viewing and managing cached Hugging Face models."""

import streamlit as st

from src.models.registry import get_registry


def render() -> None:
    """Render the Model Registry page."""
    st.markdown("## Model Registry")
    st.caption("Centralized lazy-loaded Hugging Face pipelines with automatic CPU fallback.")

    registry = get_registry()
    for info in registry.list_models():
        badge_cls = "pill-green" if info["status"] == "Loaded" else "pill-gray"
        st.markdown(
            f"""
            <div class="swapdel-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong>{info['model_id']}</strong><br/>
                        <span style="color:#6B7280; font-size:0.85rem;">Task: {info['task']} · Key: <code>{info['key']}</code></span>
                    </div>
                    <div>
                        <span class="pill {badge_cls}">{info['status']}</span>
                        <span class="pill pill-blue">{info['device']}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    if col1.button("Pre-warm All Models", type="primary"):
        with st.spinner("Loading models into memory..."):
            registry.get_pipeline("classifier")
            registry.get_pipeline("sentiment")
        st.success("All models loaded and cached.")
        st.rerun()

    if col2.button("Clear Model Cache"):
        registry.clear_cache()
        st.info("Model cache cleared.")
        st.rerun()
