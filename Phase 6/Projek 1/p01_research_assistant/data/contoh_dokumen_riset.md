# Arsitektur Retrieval-Augmented Generation (RAG) Modern

Retrieval-Augmented Generation (RAG) menggabungkan pencarian informasi berbasis vektor dengan kemampuan generasi bahasa alami dari Large Language Model (LLM).

## Tahapan Utama Pipeline RAG
1. Document Ingestion: Memecah dokumen PDF atau teks menjadi potongan (chunks) berukuran 500-800 karakter dengan overlap 100 karakter agar konteks antar-paragraf tetap terjaga.
2. Vector Embedding: Mengubah setiap potongan teks menjadi vektor numerik menggunakan model embedding seperti nomic-embed-text dan menyimpannya secara persisten di ChromaDB.
3. Semantic Retrieval & Citation: Ketika pengguna mengajukan pertanyaan, sistem mencari potongan paling relevan berdasarkan cosine similarity dan mewajibkan LLM menyertakan sitasi [Source N] pada setiap klaim faktual.
