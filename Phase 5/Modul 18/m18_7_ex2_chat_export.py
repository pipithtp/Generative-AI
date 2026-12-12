import json
from datetime import datetime
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="AI Chat + Export", page_icon="💾", layout="centered")
st.title("💬 AI Chat with JSON Export")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


client = get_client()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", ["qwen2.5:3b", "llama3.2:3b", "llama3.1:latest"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=90,
    )

    st.divider()
    st.subheader("Conversation Actions")

    # Serialisasi riwayat chat ke JSON untuk diunduh
    export_payload = {
        "exported_at": datetime.now().isoformat(),
        "model": model,
        "system_prompt": system_prompt,
        "message_count": len(st.session_state.messages),
        "messages": st.session_state.messages,
    }
    json_str = json.dumps(export_payload, indent=2, ensure_ascii=False)

    st.download_button(
        label="📥 Export Chat as JSON",
        data=json_str,
        file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        disabled=len(st.session_state.messages) == 0,
    )

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        api_messages = [{"role": "system", "content": system_prompt}] + st.session_state.messages

        def stream_generator():
            stream = client.chat.completions.create(
                model=model,
                messages=api_messages,
                temperature=temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        reply = st.write_stream(stream_generator())

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()  # Refresh agar tombol Download langsung aktif setelah balasan pertama