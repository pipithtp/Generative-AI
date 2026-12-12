import streamlit as st
import chromadb
from openai import OpenAI

st.set_page_config(page_title="RAG Chat (Ollama)", page_icon="📚", layout="wide")
st.title("📚 Chat with Your Documents")


# ── Client & Vector Store (cached) ────────────────────────────────────────────
@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )


@st.cache_resource
def get_vector_store():
    chroma_client = chromadb.Client()
    return chroma_client.get_or_create_collection(
        name="uploaded_docs",
        metadata={"hnsw:space": "cosine"},
    )


client = get_client()
collection = get_vector_store()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0


# ── Helpers ───────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return chunks


def embed(texts: list[str], embed_model: str = "nomic-embed-text:latest") -> list[list[float]]:
    resp = client.embeddings.create(model=embed_model, input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, filename: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    doc_id = f"doc_{st.session_state.doc_counter}"
    st.session_state.doc_counter += 1
    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[str]:
    if collection.count() == 0:
        return []
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas"],
    )
    return results["documents"][0]


# ── Sidebar: file upload & settings ───────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    chat_model = st.selectbox(
        "Chat Model",
        ["llama3.2:3b", "qwen2.5:3b", "llama3.1:latest"],
    )

    st.divider()
    st.header("Upload Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n = index_document(text, file.name)
                    st.session_state.indexed_files.append(file.name)
                st.success(f"{file.name}: {n} chunks indexed")

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for f in st.session_state.indexed_files:
            st.caption(f"✓ {f}")

    st.divider()
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    show_src = st.checkbox("Show retrieved context", value=False)

    if st.button("Clear all"):
        st.session_state.messages = []
        st.session_state.indexed_files = []
        # Hapus juga seluruh dokumen dari koleksi ChromaDB
        existing_ids = collection.get()["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)
        st.rerun()


# ── Main chat ─────────────────────────────────────────────────────────────────
col_chat, col_context = st.columns([3, 1]) if show_src else (st.container(), None)

with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Retrieve context
        chunks = retrieve(user_input, k=k)
        context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."

        if show_src and col_context:
            with col_context:
                st.subheader("Retrieved context")
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk {i}"):
                        st.caption(chunk[:300])

        if show_src and col_context:
            with col_context:
                st.subheader("Retrieved context")
                if not chunks:
                    st.warning("Belum ada chunk yang terambil.")
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk {i}", expanded=True):
                        st.caption(chunk[:300])

        system = (
            "You are a helpful document assistant. Answer the user's question accurately "
            "based ONLY on the provided context. Respond in the same language as the user's question."
        )

        # Gabungkan context langsung ke pesan user terakhir agar model 3B tidak bingung
        augmented_user_prompt = f"""Context from uploaded document:
{context}

Question: {user_input}"""

        # Ambil riwayat sebelumnya (tanpa pesan user terakhir yang mentah) + pesan user yang sudah diberi konteks
        history_without_last = st.session_state.messages[:-1]
        api_messages = (
            [{"role": "system", "content": system}]
            + history_without_last
            + [{"role": "user", "content": augmented_user_prompt}]
        )

        with st.chat_message("assistant"):
            def stream_generator():
                stream = client.chat.completions.create(
                    model=chat_model,
                    max_tokens=1024,
                    messages=api_messages,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta

            reply = st.write_stream(stream_generator())

        st.session_state.messages.append({"role": "assistant", "content": reply})