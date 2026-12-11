from dataclasses import dataclass
from m15_3_embedding_indexing import RAGIndexer, embed_texts


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        if self._collection.count() == 0:
            return []

        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks = []

        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(similarity, 4),
                    metadata=meta,
                )
            )

        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── Contoh uji coba retrieval dari database yang sudah di-index di 15.3 ───────
if __name__ == "__main__":
    indexer = RAGIndexer(
        collection_name="test_rag",
        persist_dir="./Phase 4/Modul 15/rag_index",
    )
    retriever = RAGRetriever(indexer._collection)

    query = "Apa fungsi ChromaDB?"
    hasil = retriever.retrieve(query, k=2)

    print(f"Query: '{query}'\n")
    for item in hasil:
        print(f"[Score: {item.score}] ({item.doc_id} - chunk {item.chunk_index}): {item.text}")