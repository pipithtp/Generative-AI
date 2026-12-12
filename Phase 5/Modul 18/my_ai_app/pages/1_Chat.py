import streamlit as st
from utils.clients import get_ollama_client
from components.sidebar import render_sidebar
from components.chat import init_session, render_messages

st.set_page_config(page_title="Chat", page_icon="💬", layout="centered")
st.title("💬 General AI Chat")

client = get_ollama_client()
model, temperature, max_tokens = render_sidebar()
init_session("chat_messages")

if st.sidebar.button("Clear Chat"):
    st.session_state.chat_messages = []
    st.rerun()

render_messages(st.session_state.chat_messages)

if user_input := st.chat_input("Type a message..."):
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        api_msgs = [{"role": "system", "content": "You are a helpful and concise AI assistant."}] + st.session_state.chat_messages

        def stream_gen():
            stream = client.chat.completions.create(
                model=model,
                messages=api_msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        reply = st.write_stream(stream_gen())
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})