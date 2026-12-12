# Generative-AI — Local LLM, RAG & Deployment Labs

Repositori ini berisi kumpulan implementasi kode, eksperimen, dan latihan praktikum mata kuliah **Generative AI** (Semester 7, D4 Teknologi Rekayasa Multimedia - PENS). Seluruh modul diadaptasi agar berjalan **100% lokal** menggunakan **Ollama** dan **ChromaDB** tanpa ketergantungan pada API berbayar.

## Tech Stack & Model Lokal
* **Inference Engine:** Ollama (`http://localhost:11434/v1`)
* **Chat & Reasoning Models:** `llama3.2:3b`, `qwen2.5:3b`, `llama3.1:latest`
* **Embedding Model:** `nomic-embed-text:latest`
* **Vector Database:** ChromaDB (Persistent & In-Memory)
* **Persistent Memory Store:** SQLite3
* **Deployment & UI:** Streamlit

## Struktur Folder Proyek

### Phase 1 – Phase 3: Foundations, Prompting & Fine-Tuning
* **Modul 1 – 8:** Dasar-dasar LLM, *prompt engineering*, *structured outputs*, dan *function calling*.
* **Modul 9 – 14:** Evaluasi model, keamanan AI, serta eksperimen LoRA / fine-tuning lokal (`lora_qa_output`).

### Phase 4: RAG & Memory Systems
* **Modul 15 — RAG Architecture & Pipeline:**
  * Strategi *chunking* (`fixed_char_chunk`, `recursive_split`, `sentence_chunk`).
  * Vector indexing menggunakan ChromaDB dan `nomic-embed-text:latest`.
  * *Retrieval pipeline*, injeksi konteks ke prompt, *LLM-as-judge reranking*, serta *end-to-end* `RAGPipeline`.
* **Modul 16 — Advanced Retrieval:**
  * *Hypothetical Document Embeddings* (HyDE).
  * *Self-Query Retrieval* dengan validasi skema metadata.
  * *Reciprocal Rank Fusion* (RRF) dan *Hybrid Search* (BM25 + Dense Vector).
  * *Multi-Hop Reasoning* dan *RAG Evaluation Framework* (*Faithfulness*, *Answer Relevance*, *Context Recall*).
* **Modul 17 — Memory Systems:**
  * *Window Memory*, *Summary Memory*, dan *Entity Memory*.
  * *Cross-Session Persistence* menggunakan database SQLite.
  * *Vector Memory* untuk pencarian riwayat percakapan jangka panjang dan *Hybrid Memory*.

### Phase 5: Deployment & Production
* **Modul 18 — Web Interfaces with Streamlit:**
  * `m18_2_chat_app.py`: Aplikasi chat minimal dengan dukungan *real-time streaming* dari Ollama.
  * `m18_3_rag_chat_app.py`: Aplikasi *Document Q&A* berbasis RAG dengan fitur unggah file `.txt` / `.md` dan inspeksi *retrieved context*.

## Cara Menjalankan Aplikasi Web (Streamlit)
1. Pastikan server lokal Ollama sudah aktif (`ollama serve`).
2. Jalankan perintah berikut di terminal VS Code:
   ```bash
   python -m streamlit run "Phase 5/Modul 18/m18_3_rag_chat_app.py"