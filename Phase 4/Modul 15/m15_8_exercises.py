import re
import sys
import json
import shutil
import argparse
from pathlib import Path
from collections import defaultdict
from openai import OpenAI

# Mengimpor langsung dari ketiga file 15.2 yang sudah ada di folder Modul 15
from m15_2_chunking import Chunk, fixed_char_chunk
from m15_2_recursive_split import recursive_split
from m15_2_sentence_chunking import sentence_chunk
from m15_3_embedding_indexing import RAGIndexer
from m15_4_retrieval_pipeline import RAGRetriever, RetrievedChunk

ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


# ==============================================================================
# EXERCISE 1: Document Ingestion CLI
# ==============================================================================
def ingest_directory(
    input_dir: str,
    collection_name: str = "cli_ingested_docs",
    persist_dir: str = "./Phase 4/Modul 15/rag_index",
    strategy: str = "recursive",
    chunk_size: int = 400,
    overlap: int = 50,
) -> None:
    folder = Path(input_dir)
    if not folder.exists() or not folder.is_dir():
        print(f"Error: Direktori '{input_dir}' tidak ditemukan.")
        return

    files = list(folder.rglob("*.txt")) + list(folder.rglob("*.md"))
    if not files:
        print(f"Tidak ada file .txt atau .md di '{input_dir}'.")
        return

    indexer = RAGIndexer(collection_name=collection_name, persist_dir=persist_dir)
    all_chunks: list[Chunk] = []

    for file_path in files:
        content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            continue

        doc_id = file_path.stem
        if strategy == "fixed":
            chunks = fixed_char_chunk(content, doc_id, chunk_size=chunk_size, overlap=overlap)
        elif strategy == "sentence":
            sentences_per_chunk = max(1, chunk_size // 100)
            chunks = sentence_chunk(content, doc_id, sentences_per_chunk=sentences_per_chunk)
        else:
            chunks = recursive_split(content, doc_id, chunk_size=chunk_size, overlap=overlap)

        all_chunks.extend(chunks)
        print(f"Parsed '{file_path.name}' -> {len(chunks)} chunks")

    if all_chunks:
        indexer.index_chunks(all_chunks, extra_metadata={"ingested_from": str(folder)})


# ==============================================================================
# EXERCISE 2: ChunkQualityScorer
# ==============================================================================
class ChunkQualityScorer:
    """
    Menilai kualitas chunk (0.0 - 1.0) berdasarkan:
    1. Average sentence length (ideal: 8 - 30 kata per kalimat)
    2. Vocabulary richness (unique words / total words)
    3. Mid-sentence ending check (apakah diakhiri tanda baca akhir kalimat . ! ?)
    """

    def score(self, chunk: Chunk) -> float:
        text = chunk.text.strip()
        if not text:
            return 0.0

        words = re.findall(r"\b\w+\b", text.lower())
        if not words:
            return 0.0

        # 1. Vocabulary richness (bobot 0.35)
        vocab_richness = len(set(words)) / len(words)
        vocab_score = min(1.0, vocab_richness / 0.7) * 0.35

        # 2. Average sentence length (bobot 0.35)
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        avg_len = len(words) / max(1, len(sentences))
        if 8 <= avg_len <= 30:
            len_score = 0.35
        elif avg_len < 8:
            len_score = (avg_len / 8) * 0.35
        else:
            len_score = max(0.0, (1 - (avg_len - 30) / 30)) * 0.35

        # 3. Ends cleanly (bobot 0.30)
        ends_cleanly = text[-1] in {".", "!", "?", '"', "'"}
        ending_score = 0.30 if ends_cleanly else 0.0

        return round(vocab_score + len_score + ending_score, 4)

    def filter_chunks(self, chunks: list[Chunk], threshold: float = 0.6) -> list[Chunk]:
        return [c for c in chunks if self.score(c) >= threshold]


# ==============================================================================
# EXERCISE 3: Compare Chunk Sizes (256, 512, 1024) using Precision@3
# ==============================================================================
def evaluate_chunk_sizes() -> None:
    corpus = {
        "doc_indexing": (
            "Indexing is the offline stage of RAG. Raw documents are loaded, split into smaller chunks, "
            "converted into dense vector embeddings using an embedding model, and stored inside a vector database "
            "like ChromaDB or FAISS along with metadata for filtering."
        ),
        "doc_retrieval": (
            "Retrieval happens online when a user submits a query. The query is embedded with the same model, "
            "and cosine similarity search finds the top-k nearest vectors. Optional metadata filtering narrows the search space."
        ),
        "doc_reranking": (
            "Reranking improves precision after initial vector retrieval. A cross-encoder or an LLM-as-judge scores "
            "each candidate chunk directly against the query on a scale of 0 to 10, reordering the top results."
        ),
        "doc_chunking": (
            "Chunking splits long documents into semantically self-contained units. Fixed-size character chunking is fast "
            "but may cut sentences in half. Recursive character splitting respects paragraph and sentence boundaries, "
            "while an overlap of 10 to 15 percent preserves context across edges."
        ),
        "doc_failures": (
            "Common RAG failure modes include retrieval failure when the right chunk is missed, context window overflow "
            "when too many chunks dilute the signal, hallucination when the LLM ignores context, and stale index issues."
        ),
    }

    eval_pairs = [
        ("What happens during the offline stage of RAG?", "doc_indexing"),
        ("Which database stores dense vector embeddings and metadata?", "doc_indexing"),
        ("How does online retrieval find the nearest vectors?", "doc_retrieval"),
        ("What narrows the search space during vector search?", "doc_retrieval"),
        ("How does LLM-as-judge improve retrieval precision?", "doc_reranking"),
        ("What scale is used when reranking candidate chunks?", "doc_reranking"),
        ("Why is recursive splitting better than fixed-size chunking?", "doc_chunking"),
        ("How much overlap preserves context across chunk boundaries?", "doc_chunking"),
        ("What causes context window overflow in RAG?", "doc_failures"),
        ("What happens when the vector database has not been updated?", "doc_failures"),
    ]

    temp_dir = Path("./Phase 4/Modul 15/eval_temp_index")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    print("\n--- EXERCISE 3: Precision@3 Comparison ---")
    for size in [256, 512, 1024]:
        overlap = int(size * 0.15)
        indexer = RAGIndexer(collection_name=f"eval_size_{size}", persist_dir=str(temp_dir))

        all_chunks: list[Chunk] = []
        for doc_id, text in corpus.items():
            all_chunks.extend(recursive_split(text, doc_id, chunk_size=size, overlap=overlap))
        indexer.index_chunks(all_chunks)

        retriever = RAGRetriever(indexer._collection)
        precisions = []

        for query, expected_doc in eval_pairs:
            results = retriever.retrieve(query, k=3)
            hits = sum(1 for r in results if r.doc_id == expected_doc)
            precisions.append(hits / 3.0)

        avg_p3 = sum(precisions) / len(precisions)
        print(f"Chunk Size {size:4d} (overlap {overlap:3d}) -> Mean Precision@3: {avg_p3:.4f}")


# ==============================================================================
# EXERCISE 4: Query Expansion + Reciprocal Rank Fusion (RRF)
# ==============================================================================
def expand_query_with_llm(query: str, model: str = "llama3.2:3b") -> list[str]:
    prompt = f"""Generate 3 semantically different paraphrases of the following search query to improve document retrieval.
Return ONLY a JSON object with a "queries" list of 3 strings.

Original Query: {query}
Format: {{"queries": ["paraphrase 1", "paraphrase 2", "paraphrase 3"]}}"""

    response = ollama_client.chat.completions.create(
        model=model,
        temperature=0.3,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    try:
        data = json.loads(response.choices[0].message.content)
        paraphrases = data.get("queries", [])
        if isinstance(paraphrases, list):
            return [query] + [str(q) for q in paraphrases[:3]]
    except (json.JSONDecodeError, TypeError):
        pass

    return [query]


def retrieve_with_rrf(
    query: str,
    retriever: RAGRetriever,
    top_k: int = 3,
    rrf_k: int = 60,
    model: str = "llama3.2:3b",
) -> list[RetrievedChunk]:
    queries = expand_query_with_llm(query, model=model)
    print(f"\nExpanded Queries ({len(queries)}):")
    for idx, q in enumerate(queries):
        print(f"  {idx+1}. {q}")

    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_lookup: dict[str, RetrievedChunk] = {}

    for q in queries:
        results = retriever.retrieve(q, k=top_k * 2)
        for rank, chunk in enumerate(results, start=1):
            uid = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            rrf_scores[uid] += 1.0 / (rrf_k + rank)
            if uid not in chunk_lookup:
                chunk_lookup[uid] = chunk

    sorted_uids = sorted(rrf_scores.keys(), key=lambda uid: rrf_scores[uid], reverse=True)

    fused_results: list[RetrievedChunk] = []
    for uid in sorted_uids[:top_k]:
        c = chunk_lookup[uid]
        c.score = round(rrf_scores[uid], 6)
        fused_results.append(c)

    return fused_results


# ==============================================================================
# MAIN RUNNER (Bisa dijalankan lewat tombol Play maupun argumen CLI)
# ==============================================================================
if __name__ == "__main__":
    # Jika dijalankan dengan argumen CLI (misal: --input-dir ./sample_docs)
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="Ingest .txt and .md documents into ChromaDB.")
        parser.add_argument("--input-dir", type=str, required=True, help="Path folder dokumen")
        parser.add_argument("--collection", type=str, default="cli_docs", help="Nama koleksi ChromaDB")
        parser.add_argument("--chunk-strategy", type=str, choices=["fixed", "recursive", "sentence"], default="recursive")
        parser.add_argument("--chunk-size", type=int, default=400)
        parser.add_argument("--overlap", type=int, default=50)

        args = parser.parse_args()
        ingest_directory(
            input_dir=args.input_dir,
            collection_name=args.collection,
            strategy=args.chunk_strategy,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
    else:
        # Jika langsung menekan tombol Play (▷) di VS Code, jalankan Exercise 1-4 sekaligus
        print("--- EXERCISE 1: Ingest ./sample_docs ---")
        ingest_directory(
            input_dir="./sample_docs",
            collection_name="cli_docs",
            strategy="recursive",
            chunk_size=400,
            overlap=50,
        )

        print("\n--- EXERCISE 2: ChunkQualityScorer ---")
        scorer = ChunkQualityScorer()
        test_chunks = [
            Chunk("RAG combines retrieval and generation to produce grounded answers.", "d1", 0, 0, 68),
            Chunk("the the the cut off mid", "d1", 1, 69, 92),
        ]
        for c in test_chunks:
            print(f"Score: {scorer.score(c):.4f} | Text: '{c.text}'")
        filtered = scorer.filter_chunks(test_chunks, threshold=0.6)
        print(f"Lolos filter (>= 0.6): {len(filtered)} dari {len(test_chunks)} chunks")

        evaluate_chunk_sizes()

        print("\n--- EXERCISE 4: Query Expansion + RRF ---")
        indexer = RAGIndexer(
            collection_name="cli_docs",
            persist_dir="./Phase 4/Modul 15/rag_index",
        )
        retriever = RAGRetriever(indexer._collection)
        rrf_hits = retrieve_with_rrf("What is RAG and how does it work?", retriever, top_k=2)

        print("\nTop RRF Results:")
        for item in rrf_hits:
            print(f"- [RRF Score: {item.score}] ({item.doc_id}): {item.text[:80]}...")