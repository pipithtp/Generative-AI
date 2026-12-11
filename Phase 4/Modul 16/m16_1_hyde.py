import sys
from pathlib import Path
from openai import OpenAI

# Tambahkan path folder Modul 15 agar bisa mengimpor RAGIndexer, RAGRetriever, dll.
modul_15_path = Path(__file__).resolve().parent.parent / "Modul 15"
if str(modul_15_path) not in sys.path:
    sys.path.append(str(modul_15_path))

from m15_3_embedding_indexing import RAGIndexer, embed_texts
from m15_4_retrieval_pipeline import RAGRetriever, RetrievedChunk

# Arahkan OpenAI client ke server lokal Ollama
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


def generate_hypothetical_document(
    query: str,
    model: str = "llama3.2:3b",
) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    system_prompt = (
        "Write a short, factual passage (3-5 sentences) that would directly answer "
        "the given question. Write as if you are the ideal document that should be retrieved. "
        "Be specific and informative. Do not say 'this passage' - just write the content."
    )

    response = ollama_client.chat.completions.create(
        model=model,
        max_tokens=300,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content.strip()


def hyde_retrieve(
    query: str,
    retriever: RAGRetriever,
    k: int = 5,
    use_both: bool = True,
    model: str = "llama3.2:3b",
) -> list[RetrievedChunk]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    total_docs = retriever._collection.count()
    if total_docs == 0:
        return []

    n_results = min(k, total_docs)

    # 1. Generate hypothesis
    hypothesis = generate_hypothetical_document(query, model=model)
    print(f"Hypothesis: {hypothesis[:120]}...\n")

    # 2. Embed hypothesis (and original query) for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # 3. Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta,
                )
            )

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )

        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        doc_id=meta.get("doc_id", ""),
                        chunk_index=meta.get("chunk_index", 0),
                        score=round(1 - dist / 2, 4),
                        metadata=meta,
                    )
                )

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


# ── Contoh pengujian HyDE menggunakan database ChromaDB dari Modul 15 ─────────
if __name__ == "__main__":
    indexer = RAGIndexer(
        collection_name="full_rag_demo",
        persist_dir="./Phase 4/Modul 15/rag_index",
    )
    retriever = RAGRetriever(indexer._collection)

    query = "Mengapa sistem RAG bisa mengalami halusinasi atau gagal mengambil dokumen?"
    print(f"Original Query: '{query}'\n")

    results = hyde_retrieve(query, retriever, k=3, use_both=True, model="llama3.2:3b")

    print("Top Retrieved Chunks (HyDE + Query):")
    for item in results:
        print(f"- [Score: {item.score}] ({item.doc_id} - chunk {item.chunk_index}): {item.text[:90]}...")