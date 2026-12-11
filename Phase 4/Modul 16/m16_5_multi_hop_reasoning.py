import sys
import json
from pathlib import Path
from openai import OpenAI

# Tambahkan path folder Modul 15 agar bisa mengimpor RAGIndexer & RAGRetriever
modul_15_path = Path(__file__).resolve().parent.parent / "Modul 15"
if str(modul_15_path) not in sys.path:
    sys.path.append(str(modul_15_path))

from m15_3_embedding_indexing import RAGIndexer  # type: ignore
from m15_4_retrieval_pipeline import RAGRetriever, RetrievedChunk  # type: ignore

# Arahkan OpenAI client ke server lokal Ollama
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
    model: str = "llama3.2:3b",
) -> dict:
    """
    After a first retrieval round, ask the LLM if additional queries
    are needed to fully answer the question.
    """
    response = ollama_client.chat.completions.create(
        model=model,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return ONLY valid JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )

    try:
        return json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        return {"needs_more": False, "follow_up_queries": []}


def multi_hop_rag(
    question: str,
    retriever: RAGRetriever,
    max_hops: int = 3,
    k_per_hop: int = 3,
    model: str = "llama3.2:3b",
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
            model=model,
        )

        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break

        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f" Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


# ── Contoh uji coba Multi-Hop RAG ─────────────────────────────────────────────
if __name__ == "__main__":
    indexer = RAGIndexer(
        collection_name="full_rag_demo",
        persist_dir="./Phase 4/Modul 15/rag_index",
    )
    retriever = RAGRetriever(indexer._collection)

    question = "Bagaimana tahap Indexing bekerja pada RAG dan apa masalah yang terjadi jika tahap itu gagal?"
    print(f"Hop 1: searching for '{question}'")

    result = multi_hop_rag(
        question=question,
        retriever=retriever,
        max_hops=3,
        k_per_hop=2,
        model="llama3.2:3b",
    )

    print("\n" + "=" * 50)
    print(f"Total Hops   : {result['hops']}")
    print(f"Queries Used : {result['queries_used']}")
    print(f"Total Chunks : {len(result['chunks'])}")
    print("-" * 50)
    for c in result["chunks"]:
        print(f"- ({c.doc_id} - chunk {c.chunk_index}): {c.text[:90]}...")