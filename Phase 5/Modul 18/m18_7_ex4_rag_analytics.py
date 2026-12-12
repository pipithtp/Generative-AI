import time
import streamlit as st
import chromadb
from openai import OpenAI

st.set_page_config(page_title="RAG Chat + Analytics", page_icon="📊", layout="wide")
st.title("📊 RAG Chat with Live Usage Analytics")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


@st.cache_resource
def get_vector_store():
    chroma = chromadb.Client()
    return chroma.get_or_create_collection(
        name="rag_analytics_docs",
        metadata={"hnsw:space": "cosine"},
    )


client = get_client()
collection = get_vector_store()

# ── Session state untuk chat & analytics ──────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "analytics" not in st.session_state:
    st.session_state.analytics = {
        "total_queries": 0,
        "total_tokens": 0,
        "retrieval_latencies": [],  # dalam milidetik (ms)
    }


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model="nomic-embed-text:latest", input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, filename: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    prefix = f"doc_{len(st.session_state.indexed_files)}"
    collection.add(
        ids=[f"{prefix}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve_with_timing(query: str, k: int = 4) -> tuple[list[str], float]:
    start = time.perf_counter()
    if collection.count() == 0:
        return [], (time.perf_counter() - start) * 1000.0
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents"],
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return results["documents"][0], latency_ms


# ── Sidebar: Live Usage Analytics Dashboard & Upload ──────────────────────────
with st.sidebar:
    st.header("📈 Live Usage Analytics")
    stats = st.session_state.analytics
    latencies = stats["retrieval_latencies"]
    avg_latency_ms = (sum(latencies) / len(latencies)) if latencies else 0.0

    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Total Queries", stats["total_queries"])
    m_col2.metric("Total Tokens", stats["total_tokens"])
    st.metric("Avg Retrieval Latency", f"{avg_latency_ms:.1f} ms")

    st.divider()
    st.header("⚙️ Settings & Upload")
    chat_model = st.selectbox("Chat Model", ["qwen2.5:3b", "llama3.2:3b", "llama3.1:latest"])

    uploaded = st.file_uploader("Upload .txt or .md files", type=["txt", "md"], accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            if f.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {f.name}..."):
                    text = f.read().decode("utf-8", errors="ignore")
                    n = index_document(text, f.name)
                    st.session_state.indexed_files.append(f.name)
                st.success(f"{f.name}: {n} chunks")

    k = st.slider("Chunks to retrieve", 1, 8, 4)

    if st.button("Reset Session & Metrics"):
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.session_state.analytics = {"total_queries": 0, "total_tokens": 0, "retrieval_latencies": []}
        ids = collection.get()["ids"]
        if ids:
            collection.delete(ids=ids)
        st.rerun()

# ── Main Chat Interface ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask a question about your uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    chunks, ret_ms = retrieve_with_timing(user_input, k=k)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    augmented_prompt = f"Context:\n{context}\n\nQuestion: {user_input}"

    api_messages = [
        {"role": "system", "content": "Answer accurately based ONLY on the provided context. Reply in the user's language."},
        *st.session_state.messages[:-1],
        {"role": "user", "content": augmented_prompt},
    ]

    token_counter = {"total": 0}

    with st.chat_message("assistant"):
        def stream_generator():
            stream = client.chat.completions.create(
                model=chat_model,
                messages=api_messages,
                max_tokens=1024,
                stream=True,
                stream_options={"include_usage": True},
            )
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    token_counter["total"] = chunk.usage.total_tokens
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        reply = st.write_stream(stream_generator())

    # Fallback estimasi token jika server tidak mengembalikan chunk usage saat streaming
    used_tokens = token_counter["total"] or (len(augmented_prompt.split()) + len(reply.split()))

    # Update metrik analitik & refresh sidebar secara langsung
    st.session_state.analytics["total_queries"] += 1
    st.session_state.analytics["total_tokens"] += used_tokens
    st.session_state.analytics["retrieval_latencies"].append(ret_ms)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()