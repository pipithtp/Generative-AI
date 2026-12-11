import csv
import sys
import shutil
from pathlib import Path
from rank_bm25 import BM25Okapi

# Hubungkan path ke Modul 15 dan Modul 16
current_dir = Path(__file__).resolve().parent
modul_15_path = current_dir.parent / "Modul 15"
for p in [str(current_dir), str(modul_15_path)]:
    if p not in sys.path:
        sys.path.append(p)

from m15_2_chunking import Chunk  # type: ignore
from m15_3_embedding_indexing import RAGIndexer, embed_texts  # type: ignore
from m15_4_retrieval_pipeline import RAGRetriever  # type: ignore
from m15_7_rag_pipeline import RAGPipeline  # type: ignore

from m16_1_hyde import hyde_retrieve  # type: ignore
from m16_2_self_query import self_query_parse, apply_filters_to_chroma  # type: ignore
from m16_3_reciprocal_rank_fusion import RankedResult, reciprocal_rank_fusion  # type: ignore
from m16_4_hybrid_search import tokenize  # type: ignore
from m16_6_rag_evaluation import RAGEvalResult, run_rag_eval  # type: ignore


# ==============================================================================
# SHARED EVALUATION CORPUS (Digunakan untuk Exercise 1 & Exercise 3)
# ==============================================================================
CORPUS_DOCS = {
    "doc_rag_intro": (
        "Retrieval-Augmented Generation (RAG) combines an information retriever with a generative LLM. "
        "Instead of relying purely on parametric weights, the model fetches relevant external documents at inference time."
    ),
    "doc_chunking": (
        "Chunking splits long documents into smaller semantic units. Recursive character splitting divides text along "
        "paragraphs and sentences, while an overlap of 10 to 15 percent preserves context across chunk boundaries."
    ),
    "doc_hyde": (
        "Hypothetical Document Embeddings (HyDE) prompts an LLM to write a hypothetical answer passage first, "
        "embeds that synthetic passage, and searches the vector database to bridge the gap between short queries and dense docs."
    ),
    "doc_hybrid": (
        "Hybrid search blends sparse keyword matching via BM25 with dense vector similarity search. "
        "BM25 excels at exact technical terms and IDs, while dense embeddings capture semantic intent."
    ),
    "doc_rerank": (
        "Reranking applies a cross-encoder or LLM-as-judge after initial top-k retrieval to score each candidate "
        "from 0 to 10, improving precision before injecting context into the final prompt."
    ),
    "doc_eval": (
        "RAG evaluation measures four core metrics: Context Precision, Context Recall, Faithfulness to prevent "
        "hallucination, and Answer Relevance to verify the response actually solves the user question."
    ),
}

TEST_QUERIES_10 = [
    # Direct / keyword-heavy queries
    ("What is BM25 used for in hybrid search?", "doc_hybrid", "keyword"),
    ("How much overlap percentage is recommended in chunking?", "doc_chunking", "keyword"),
    ("What are the four core metrics in RAG evaluation?", "doc_eval", "keyword"),
    # Conceptual / abstract / indirect queries (HyDE biasanya unggul di sini)
    ("Why do short user questions fail to match long technical articles in vector space?", "doc_hyde", "conceptual"),
    ("How can I stop my AI assistant from inventing facts not present in the source files?", "doc_eval", "conceptual"),
    ("My initial vector search brings back noisy results; how do I reorder them accurately?", "doc_rerank", "conceptual"),
    ("How does a language model answer questions about private company files without retraining?", "doc_rag_intro", "conceptual"),
    ("What happens when a paragraph gets cut abruptly at the edge of a text block?", "doc_chunking", "conceptual"),
    ("How do we combine exact word frequency scoring with semantic meaning?", "doc_hybrid", "conceptual"),
    ("What technique generates a fake ideal answer before doing similarity search?", "doc_hyde", "conceptual"),
]


def setup_eval_retriever() -> RAGRetriever:
    temp_dir = current_dir / "ex_temp_index"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    indexer = RAGIndexer(collection_name="m16_eval_corpus", persist_dir=str(temp_dir))
    chunks = [
        Chunk(text=text, doc_id=doc_id, chunk_index=0, char_start=0, char_end=len(text))
        for doc_id, text in CORPUS_DOCS.items()
    ]
    indexer.index_chunks(chunks)
    return RAGRetriever(indexer._collection)


# ==============================================================================
# EXERCISE 1: HyDE vs Standard Retrieval Precision@3
# ==============================================================================
def run_exercise_1(retriever: RAGRetriever) -> None:
    print("\n" + "=" * 65)
    print("EXERCISE 1: Precision@3 With vs Without HyDE (10 Queries)")
    print("=" * 65)

    p3_no_hyde, p3_with_hyde = [], []
    by_type = {"keyword": {"no_hyde": [], "hyde": []}, "conceptual": {"no_hyde": [], "hyde": []}}

    for query, expected_doc, q_type in TEST_QUERIES_10:
        # Without HyDE
        res_std = retriever.retrieve(query, k=3)
        score_std = sum(1 for r in res_std if r.doc_id == expected_doc) / 3.0
        p3_no_hyde.append(score_std)
        by_type[q_type]["no_hyde"].append(score_std)

        # With HyDE
        res_hyde = hyde_retrieve(query, retriever, k=3, use_both=True, model="llama3.2:3b")
        score_hyde = sum(1 for r in res_hyde if r.doc_id == expected_doc) / 3.0
        p3_with_hyde.append(score_hyde)
        by_type[q_type]["hyde"].append(score_hyde)

    print(f"\nOverall Mean Precision@3 (Without HyDE) : {sum(p3_no_hyde)/len(p3_no_hyde):.4f}")
    print(f"Overall Mean Precision@3 (With HyDE)    : {sum(p3_with_hyde)/len(p3_with_hyde):.4f}")
    for q_type in ["keyword", "conceptual"]:
        nh = sum(by_type[q_type]["no_hyde"]) / len(by_type[q_type]["no_hyde"])
        hy = sum(by_type[q_type]["hyde"]) / len(by_type[q_type]["hyde"])
        print(f"  - Query Type '{q_type:<10}' -> No HyDE: {nh:.4f} | With HyDE: {hy:.4f}")
    print("Insight: Conceptual/abstract queries benefit most from HyDE because the synthetic answer aligns closer to document phrasing.")


# ==============================================================================
# EXERCISE 2: Complete Self-Query System (5 Fields, 15 Queries)
# ==============================================================================
def run_exercise_2() -> None:
    print("\n" + "=" * 65)
    print("EXERCISE 2: Self-Query System (5 Metadata Fields, 15 Queries)")
    print("=" * 65)

    schema = {
        "topic": "Main subject: rag, agents, fine_tuning, embeddings, evaluation",
        "year": "Publication year as integer (e.g., 2023, 2024, 2025, 2026)",
        "language": "Programming language: python, typescript, rust, go",
        "difficulty": "Skill level: beginner, intermediate, advanced",
        "doc_type": "Format type: tutorial, paper, benchmark, guide",
    }

    test_cases = [
        ("Beginner Python tutorials on embeddings from 2024", {"language": "python", "difficulty": "beginner"}),
        ("Advanced research papers about agents published in 2025", {"difficulty": "advanced", "doc_type": "paper"}),
        ("RAG evaluation benchmarks in Python", {"topic": "evaluation", "doc_type": "benchmark"}),
        ("Intermediate guides on fine_tuning written in Rust", {"difficulty": "intermediate", "language": "rust"}),
        ("Tutorials on RAG from 2026", {"topic": "rag", "year": 2026}),
        ("TypeScript guides for building agents", {"language": "typescript", "topic": "agents"}),
        ("Advanced benchmarks comparing embeddings in 2025", {"difficulty": "advanced", "year": 2025}),
        ("Beginner guides on fine_tuning in Python", {"difficulty": "beginner", "language": "python"}),
        ("Go tutorials about RAG systems", {"language": "go", "topic": "rag"}),
        ("Evaluation papers from 2024", {"topic": "evaluation", "year": 2024}),
        ("Intermediate Python papers on agents", {"difficulty": "intermediate", "language": "python"}),
        ("2026 benchmarks for fine_tuning", {"year": 2026, "doc_type": "benchmark"}),
        ("Beginner tutorials on agents in TypeScript", {"difficulty": "beginner", "language": "typescript"}),
        ("Advanced guides on RAG from 2025", {"difficulty": "advanced", "topic": "rag"}),
        ("Rust papers about embeddings", {"language": "rust", "doc_type": "paper"}),
    ]

    correct_count = 0
    for idx, (query, expected_kv) in enumerate(test_cases, start=1):
        parsed = self_query_parse(query, schema, model="llama3.2:3b")
        chroma_where = apply_filters_to_chroma(parsed.filters)
        extracted_map = {f.field: f.value for f in parsed.filters}

        is_valid = all(
            str(extracted_map.get(k, "")).lower() == str(v).lower()
            for k, v in expected_kv.items()
        )
        if is_valid:
            correct_count += 1

        status = "PASS" if is_valid else "PARTIAL"
        print(f"[{idx:02d}] [{status}] Query: {query}")
        print(f"      Semantic: '{parsed.semantic_query}' | Filter: {chroma_where}")

    print(f"\nVerification Accuracy: {correct_count}/{len(test_cases)} queries matched expected metadata filters.")


# ==============================================================================
# EXERCISE 3: RRF Merging (BM25 + Dense Ollama + HyDE) vs Individual Methods
# ==============================================================================
def run_exercise_3(retriever: RAGRetriever) -> None:
    print("\n" + "=" * 65)
    print("EXERCISE 3: RRF (BM25 + Dense + HyDE) vs Individual Precision@3")
    print("=" * 65)

    doc_ids = list(CORPUS_DOCS.keys())
    doc_texts = list(CORPUS_DOCS.values())
    bm25 = BM25Okapi([tokenize(t) for t in doc_texts])

    scores_bm25, scores_dense, scores_hyde, scores_rrf = [], [], [], []

    for query, expected_doc, _ in TEST_QUERIES_10:
        # (a) BM25 Retrieval
        raw_bm25 = bm25.get_scores(tokenize(query))
        ranked_bm25_idx = sorted(range(len(raw_bm25)), key=lambda i: raw_bm25[i], reverse=True)[:3]
        list_bm25 = [
            RankedResult(id=doc_ids[i], text=doc_texts[i], score=float(raw_bm25[i]))
            for i in ranked_bm25_idx
        ]

        # (b) Dense Retrieval (nomic-embed-text lokal)
        dense_hits = retriever.retrieve(query, k=3)
        list_dense = [RankedResult(id=c.doc_id, text=c.text, score=c.score) for c in dense_hits]

        # (c) HyDE Retrieval
        hyde_hits = hyde_retrieve(query, retriever, k=3, use_both=False, model="llama3.2:3b")
        list_hyde = [RankedResult(id=c.doc_id, text=c.text, score=c.score) for c in hyde_hits]

        # Merged via RRF
        list_rrf = reciprocal_rank_fusion([list_bm25, list_dense, list_hyde], k=60, top_n=3)

        scores_bm25.append(sum(1 for r in list_bm25 if r.id == expected_doc) / 3.0)
        scores_dense.append(sum(1 for r in list_dense if r.id == expected_doc) / 3.0)
        scores_hyde.append(sum(1 for r in list_hyde if r.id == expected_doc) / 3.0)
        scores_rrf.append(sum(1 for r in list_rrf if r.id == expected_doc) / 3.0)

    print(f"(a) BM25 Only Precision@3        : {sum(scores_bm25)/len(scores_bm25):.4f}")
    print(f"(b) Dense Only Precision@3       : {sum(scores_dense)/len(scores_dense):.4f}")
    print(f"(c) HyDE Only Precision@3        : {sum(scores_hyde)/len(scores_hyde):.4f}")
    print(f"==> RRF Merged (a+b+c) Prec@3    : {sum(scores_rrf)/len(scores_rrf):.4f}")


# ==============================================================================
# EXERCISE 4: RAGEvalDashboard (20 Test Cases -> CSV + Report Table)
# ==============================================================================
class RAGEvalDashboard:
    def __init__(self, pipeline: RAGPipeline, model: str = "llama3.2:3b"):
        self.pipeline = pipeline
        self.model = model

    def run_and_export(self, test_cases: list[dict], csv_path: str) -> list[RAGEvalResult]:
        print("\n" + "=" * 65)
        print(f"EXERCISE 4: RAGEvalDashboard ({len(test_cases)} Test Cases)")
        print("=" * 65)

        results = run_rag_eval(test_cases, self.pipeline, model=self.model)

        # Save to CSV
        out_file = Path(csv_path)
        with out_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["No", "Question", "Faithfulness", "Answer_Relevance", "Context_Recall", "Answer"])
            for idx, r in enumerate(results, start=1):
                writer.writerow([
                    idx,
                    r.question,
                    f"{r.faithfulness:.3f}",
                    f"{r.answer_relevance:.3f}",
                    f"{r.context_recall:.3f}",
                    r.answer.replace("\n", " "),
                ])

        # Print Per-Question Report Table
        print(f"\n{'No':<4}{'Question':<42}{'Faith':>8}{'Rel':>8}{'Recall':>8}")
        print("-" * 70)
        for idx, r in enumerate(results, start=1):
            q_short = (r.question[:39] + "...") if len(r.question) > 42 else r.question
            print(f"{idx:<4}{q_short:<42}{r.faithfulness:>8.3f}{r.answer_relevance:>8.3f}{r.context_recall:>8.3f}")

        # Print Aggregate Statistics
        print("-" * 70)
        for metric in ["faithfulness", "answer_relevance", "context_recall"]:
            vals = [getattr(r, metric) for r in results]
            print(f"AGGREGATE {metric:<18} -> Mean: {sum(vals)/len(vals):.3f} | Min: {min(vals):.3f} | Max: {max(vals):.3f}")

        print(f"\nSaved full evaluation results to: {out_file}")
        return results


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
if __name__ == "__main__":
    retriever = setup_eval_retriever()

    # 1. Jalankan Exercise 1
    run_exercise_1(retriever)

    # 2. Jalankan Exercise 2
    run_exercise_2()

    # 3. Jalankan Exercise 3
    run_exercise_3(retriever)

    # 4. Jalankan Exercise 4 (20 test cases)
    eval_indexer = RAGIndexer(
        collection_name="m16_eval_corpus",
        persist_dir=str(current_dir / "ex_temp_index"),
    )
    pipeline = RAGPipeline(indexer=eval_indexer, retriever=retriever, final_k=2)

    twenty_cases = [
        {"question": "What does RAG combine?", "ground_truth": "RAG combines an information retriever with a generative LLM."},
        {"question": "When does RAG fetch external documents?", "ground_truth": "At inference time."},
        {"question": "How does recursive character splitting divide text?", "ground_truth": "Along paragraphs and sentences."},
        {"question": "What overlap percentage preserves context across boundaries?", "ground_truth": "10 to 15 percent."},
        {"question": "What does HyDE ask the LLM to write first?", "ground_truth": "A hypothetical answer passage."},
        {"question": "Why does HyDE embed a synthetic passage?", "ground_truth": "To bridge the gap between short queries and dense documents."},
        {"question": "What two retrieval methods does hybrid search blend?", "ground_truth": "Sparse keyword matching via BM25 and dense vector similarity search."},
        {"question": "What is BM25 best at matching?", "ground_truth": "Exact technical terms and IDs."},
        {"question": "What do dense embeddings capture in hybrid search?", "ground_truth": "Semantic intent."},
        {"question": "What models are used for reranking?", "ground_truth": "A cross-encoder or LLM-as-judge."},
        {"question": "On what scale does reranking score candidate chunks?", "ground_truth": "From 0 to 10."},
        {"question": "When is reranking applied in the pipeline?", "ground_truth": "After initial top-k retrieval and before prompt injection."},
        {"question": "How many core metrics are used in RAG evaluation?", "ground_truth": "Four core metrics."},
        {"question": "Which metric prevents hallucination in RAG evaluation?", "ground_truth": "Faithfulness."},
        {"question": "What does Answer Relevance verify?", "ground_truth": "Whether the response actually solves the user question."},
        {"question": "What are the two retrieval quality metrics in RAG evaluation?", "ground_truth": "Context Precision and Context Recall."},
        {"question": "Why does RAG avoid relying purely on parametric weights?", "ground_truth": "Because it fetches relevant external documents at inference time."},
        {"question": "What is the purpose of chunking long documents?", "ground_truth": "To split them into smaller semantic units."},
        {"question": "How does reranking help the final prompt?", "ground_truth": "It improves precision before injecting context into the final prompt."},
        {"question": "What does hybrid search use for sparse keyword matching?", "ground_truth": "BM25."},
    ]

    dashboard = RAGEvalDashboard(pipeline=pipeline, model="llama3.2:3b")
    dashboard.run_and_export(
        test_cases=twenty_cases,
        csv_path=str(current_dir / "m16_7_eval_dashboard.csv"),
    )