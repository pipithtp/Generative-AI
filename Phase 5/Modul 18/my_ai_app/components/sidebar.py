import streamlit as st


def render_sidebar() -> tuple[str, float, int]:
    """Render shared model settings in the sidebar."""
    with st.sidebar:
        st.header("⚙️ Model Settings")
        default_model = st.secrets.get("DEFAULT_CHAT_MODEL", "qwen2.5:3b")
        models = ["qwen2.5:3b", "llama3.2:3b", "llama3.1:latest"]
        default_idx = models.index(default_model) if default_model in models else 0

        model = st.selectbox("Model", models, index=default_idx)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, step=0.05)
        max_tokens = st.number_input("Max tokens", min_value=64, max_value=4096, value=1024, step=64)
        st.divider()
        st.caption("Backend: Ollama Local (`localhost:11434`)")
    return model, temperature, int(max_tokens)