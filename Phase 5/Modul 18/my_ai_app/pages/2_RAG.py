import streamlit as st
from utils.clients import get_ollama_client
from utils.rag import index_document, retrieve_chunks, get_rag_collection
from components.sidebar import render_sidebar
from components.chat import init_session, render_messages

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("📚 Document Q&A (RAG)")

client = get_ollama_client()
model, temperature, max_tokens = render_sidebar()
init_session("rag_messages")
if "rag_files" not in st.session_state:
    st.session_state.rag_files = []

with st.sidebar:
    st.subheader("Upload Documents")
    uploaded = st.file_uploader("Upload .txt / .md", type=["txt", "md"], accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            if f.name not in st.session_state.rag_files:
                with st.spinner(f"Indexing {f.name}..."):
                    text = f.read().decode("utf-8", errors="ignore")
                    n = index_document(text, f.name, doc_id=f"doc_{len(st.session_state.rag_files)}")
                    st.session_state.rag_files.append(f.name)
                st.success(f"{f.name}: {n} chunks")

    k = st.slider("Top-K Chunks", 1, 6, 3)
    if st.button("Reset RAG"):
        st.session_state.rag_messages = []
        st.session_state.rag_files = []
        col = get_rag_collection()
        ids = col.get()["ids"]
        if ids:
            col.delete(ids=ids)
        st.rerun()

render_messages(st.session_state.rag_messages)

if query := st.chat_input("Ask about your documents..."):
    st.session_state.rag_messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    chunks = retrieve_chunks(query, k=k)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    augmented_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    with st.chat_message("assistant"):
        api_msgs = [
            {"role": "system", "content": "Answer using ONLY the provided context. Reply in the user's language."},
            *st.session_state.rag_messages[:-1],
            {"role": "user", "content": augmented_prompt},
        ]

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
    st.session_state.rag_messages.append({"role": "assistant", "content": reply})