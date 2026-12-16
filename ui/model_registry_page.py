"""Model Registry page: inspect Hugging Face model states, device, load times, and actions."""

import streamlit as st

from ui.components import badge_html, get_ticket_service


def render() -> None:
    """Render the Model Registry page from real ModelManager state."""
    service = get_ticket_service()

    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h2 style="margin-bottom:0.25rem;">Model Registry</h2>
            <p style="color:#6B7280; margin:0;">Centralized Hugging Face pipelines with lazy initialization, memory caching, and CPU fallback.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    models = service.get_registered_models()
    for idx, model in enumerate(models, start=1):
        is_loaded = model["status"] == "Loaded"
        status_pill = badge_html(model["status"], "green" if is_loaded else "gray")
        device_pill = badge_html(model["device"], "blue" if is_loaded else "gray")
        load_str = f"{model['load_time_ms']:.1f} ms" if model["load_time_ms"] is not None else "Not loaded yet"

        with st.container(border=True):
            top_l, top_r = st.columns([3, 1.3])
            top_l.markdown(
                f"""
                <div class="saas-label">Model {idx} · {model['task']}</div>
                <div class="saas-value">{model['display_name']}</div>
                <div class="saas-meta">Model ID: <code>{model['model_id']}</code></div>
                <p style="color:#4B5563; font-size:0.9rem; margin:0.5rem 0;">{model['description']}</p>
                """,
                unsafe_allow_html=True,
            )
            top_r.markdown(
                f"""
                <div style="text-align:right; margin-bottom:0.5rem;">
                    {status_pill} {device_pill}
                </div>
                <div class="saas-meta" style="text-align:right;">Load time: <strong>{load_str}</strong></div>
                <div style="text-align:right; margin-top:0.5rem;">
                    <a href="{model['hf_url']}" target="_blank" style="font-size:0.84rem; color:#2563EB; text-decoration:none;">View on Hugging Face &nearr;</a>
                </div>
                """,
                unsafe_allow_html=True,
            )

            btn1, btn2, _ = st.columns([1.2, 1.2, 3.6])
            if btn1.button(
                "Load Model" if not is_loaded else "Loaded",
                key=f"load_{model['key']}",
                type="primary" if not is_loaded else "secondary",
                disabled=is_loaded,
                width="stretch",
            ):
                try:
                    with st.spinner(f"Loading {model['model_id']}..."):
                        service.load_registered_model(model["key"])
                    st.success(f"{model['display_name']} loaded.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load model: {exc}")

            if btn2.button(
                "Unload",
                key=f"unload_{model['key']}",
                disabled=not is_loaded,
                width="stretch",
            ):
                service.unload_registered_model(model["key"])
                st.info(f"{model['display_name']} unloaded from memory.")
                st.rerun()

    st.write("")
    c1, c2, _ = st.columns([1.3, 1.3, 3.4])
    if c1.button("Warm Up All Models", type="primary", width="stretch"):
        try:
            with st.spinner("Initializing both Hugging Face pipelines..."):
                for model in models:
                    service.load_registered_model(model["key"])
            st.success("All registered models are loaded and cached.")
            st.rerun()
        except Exception as exc:
            st.error(f"Warm-up failed: {exc}")

    if c2.button("Clear All Caches", width="stretch"):
        service.clear_model_cache()
        st.info("All cached models unloaded.")
        st.rerun()
