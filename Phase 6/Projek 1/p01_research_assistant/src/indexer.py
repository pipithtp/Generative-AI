import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from src.ingestion import ingest_file

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text:latest")
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = str(BASE_DIR / "data" / "chroma_db")

def get_embed_client() -> OpenAI:
    return OpenAI(base_url=OLLAMA_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", "ollama"))

def embed_texts(texts: list[str], client: OpenAI) -> list[list[float]]:
    """Embed in batches of 50 using local Ollama embeddings."""
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), 50):
        batch = texts[i : i + 50]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        embeddings.extend(e.embedding for e in sorted(resp.data, key=lambda x: x.index))
    return embeddings

class ResearchIndex:
    """Manages a persistent ChromaDB collection for the research assistant."""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._chroma.get_or_create_collection(
            name="research_docs",
            metadata={"hnsw:space": "cosine"},
        )
        self._embed_client = get_embed_client()

    def indexed_sources(self) -> list[str]:
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        return sorted({m["source"] for m in results["metadatas"]})

    def is_indexed(self, filename: str) -> bool:
        return filename in self.indexed_sources()

    def add_file(self, path: str, source_name: str | None = None, chunk_size: int = 800, overlap: int = 100) -> int:
        chunks = ingest_file(path, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0
        if source_name:
            for c in chunks:
                c.source = source_name
                c.__post_init__()

        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        embeddings = embed_texts(texts, self._embed_client)
        ids = [c.doc_id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in new_chunks
        ]
        self._collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        results = self._collection.get(where={"source": {"$eq": filename}}, include=[])
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
        return len(results["ids"])

    @property
    def total_chunks(self) -> int:
        return self._collection.count()


if __name__ == "__main__":
    print("=== Test 2: src/indexer.py (ChromaDB Vector Indexing) ===")
    sample_path = BASE_DIR / "data" / "contoh_dokumen_riset.md"
    idx = ResearchIndex()
    added = idx.add_file(str(sample_path), source_name=sample_path.name)
    print(f"Chunks baru ditambahkan: {added}")
    print(f"Sumber terindeks: {idx.indexed_sources()}")
    print(f"Total chunks di ChromaDB: {idx.total_chunks}")
