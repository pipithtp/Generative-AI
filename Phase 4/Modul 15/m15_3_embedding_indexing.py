import os
import json
import numpy as np
import chromadb
from openai import OpenAI
from pathlib import Path
from dataclasses import dataclass, field

# Arahkan OpenAI client ke endpoint lokal Ollama
openai_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # wajib diisi string bebas oleh library openai, tapi diabaikan Ollama
)


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


# ── Embedding ─────────────────────────────────────────────────────────────────
def embed_texts(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    """Embed a list of texts using local Ollama model."""
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        batch_embeddings = [
            e.embedding for e in sorted(response.data, key=lambda x: x.index)
        ]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


# ── Indexing pipeline ─────────────────────────────────────────────────────────
class RAGIndexer:
    """
    Builds and manages a ChromaDB collection for RAG retrieval.
    Accepts pre-chunked Chunk objects, embeds them, and stores with metadata.
    """

    def __init__(self, collection_name: str, persist_dir: str = "./rag_index"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[Chunk], extra_metadata: dict | None = None) -> None:
        """Embed and store chunks. Skips chunks already present by ID."""
        new_chunks = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            existing = self._collection.get(ids=[chunk_id])
            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return

        texts = [c.text for _, c in new_chunks]
        embeddings = embed_texts(texts)
        ids = [cid for cid, _ in new_chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
                **(extra_metadata or {}),
            }
            for _, c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"Indexed {len(new_chunks)} new chunks. Total: {self._collection.count()}")

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self._collection.get(where={"doc_id": {"$eq": doc_id}})
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} chunks for doc '{doc_id}'")

    @property
    def count(self) -> int:
        return self._collection.count()


# ── Contoh uji coba cepat (opsional, boleh dihapus jika di-import ke file lain) ──
if __name__ == "__main__":
    sample_chunks = [
        Chunk(text="RAG menggabungkan retrieval dan generation.", doc_id="doc_1", chunk_index=0, char_start=0, char_end=43),
        Chunk(text="ChromaDB menyimpan vector embedding secara lokal.", doc_id="doc_1", chunk_index=1, char_start=44, char_end=93),
    ]
    indexer = RAGIndexer(collection_name="test_rag", persist_dir="./Phase 4/Modul 15/rag_index")
    indexer.index_chunks(sample_chunks, extra_metadata={"source": "modul_15"})