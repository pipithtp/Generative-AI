import streamlit as st

st.set_page_config(
    page_title="My Local AI Suite",
    page_icon="🚀",
    layout="wide",
)

st.title("🚀 Local AI Application Suite")
st.markdown(
    """
Selamat datang di aplikasi multi-halaman **Generative AI** yang berjalan **100% lokal** menggunakan **Ollama** dan **ChromaDB**.

Pilih fitur di menu navigasi sebelah kiri:
1. **Chat** — Percakapan umum dengan *real-time streaming*.
2. **RAG** — Tanya jawab berbasis dokumen (`.txt` / `.md`) menggunakan *vector search*.
3. **Evaluation** — Pengujian *Faithfulness* (LLM-as-a-Judge) terhadap jawaban model.
"""
)

st.info("Pastikan server lokal Ollama aktif (`ollama serve`) sebelum memulai sesi.")