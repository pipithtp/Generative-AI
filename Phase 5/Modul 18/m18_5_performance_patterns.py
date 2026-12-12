import json
import time
from pathlib import Path
import streamlit as st
import chromadb
from openai import OpenAI

st.set_page_config(page_title="Performance Patterns", page_icon="⚡", layout="centered")
st.title("⚡ Streamlit Performance & Caching Patterns")

BASE_DIR = Path(__file__).resolve().parent


# ── 1. @st.cache_resource: untuk objek NON-serialisable (Client, DB, Model) ──
@st.cache_resource
def get_ollama_client() -> OpenAI:
    return OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )


@st.cache_resource
def get_vector_store(persist_dir: str = str(BASE_DIR / "chroma_perf_db")):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(
        name="docs",
        metadata={"hnsw:space": "cosine"},
    )


# ── 2. @st.cache_data: untuk data SERIALISABLE (dict, list, DataFrame, JSON) ──
@st.cache_data(ttl=3600)  # expire otomatis setelah 1 jam (3600 detik)
def load_benchmark_results(filepath: str) -> list[dict]:
    time.sleep(1.5)  # Simulasi proses pembacaan/komputasi berat
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ── 3. Progress Indicators untuk operasi panjang (batch indexing) ───────────
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    client = get_ollama_client()
    collection = get_vector_store()

    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()

    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name}...")

        # Embedding lokal menggunakan Ollama (nomic-embed-text)
        resp = client.embeddings.create(model="nomic-embed-text:latest", input=[text])
        emb = resp.data[0].embedding

        collection.upsert(
            ids=[f"perf_doc_{i}"],
            documents=[text],
            embeddings=[emb],
            metadatas=[{"filename": name}],
        )

        progress.progress((i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}")

    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents into ChromaDB!")


# ── Demo UI Interaktif ────────────────────────────────────────────────────────
st.subheader("1. Demo @st.cache_data (TTL = 3600s)")
sample_json = BASE_DIR / "sample_benchmark.json"
if not sample_json.exists():
    sample_json.write_text(
        json.dumps(
            [
                {"model": "llama3.2:3b", "faithfulness": 0.92, "latency_s": 1.4},
                {"model": "qwen2.5:3b", "faithfulness": 0.96, "latency_s": 1.6},
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

if st.button("Load Benchmark Results"):
    start = time.perf_counter()
    data = load_benchmark_results(str(sample_json))
    elapsed = time.perf_counter() - start
    st.write(f"Waktu muat: **{elapsed:.4f} detik** *(klik kedua akan instan ~0.0001s dari cache)*")
    st.json(data)

st.divider()

st.subheader("2. Demo Progress Bar + @st.cache_resource (Ollama & ChromaDB)")
if st.button("Run Batch Indexing"):
    sample_texts = [
        "Modul 15 membahas arsitektur dasar RAG, chunking, dan vector indexing.",
        "Modul 16 membahas HyDE, Self-Query Retrieval, RRF, dan Hybrid Search.",
        "Modul 17 membahas Window Memory, Summary Memory, Entity Memory, dan Vector Memory.",
        "Modul 18 membahas deployment antarmuka web AI menggunakan Streamlit.",
    ]
    sample_names = ["modul_15.md", "modul_16.md", "modul_17.md", "modul_18.md"]
    index_with_progress(sample_texts, sample_names)
    st.caption(f"Total dokumen tersimpan di ChromaDB: **{get_vector_store().count()}**")