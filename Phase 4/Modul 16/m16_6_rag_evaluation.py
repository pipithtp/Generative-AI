import sys
import json
from pathlib import Path
from dataclasses import dataclass
from openai import OpenAI

# Tambahkan path folder Modul 15 agar bisa mengimpor RAGPipeline, RAGIndexer, dll.
modul_15_path = Path(__file__).resolve().parent.parent / "Modul 15"
if str(modul_15_path) not in sys.path:
    sys.path.append(str(modul_15_path))

from m15_3_embedding_indexing import RAGIndexer  # type: ignore
from m15_4_retrieval_pipeline import RAGRetriever  # type: ignore
from m15_7_rag_pipeline import RAGPipeline  # type: ignore

# Arahkan OpenAI client ke endpoint lokal Ollama
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info


def evaluate_faithfulness(
    answer: str,
    context: str,
    model: str = "llama3.2:3b",
) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = ollama_client.chat.completions.create(
        model=model,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return ONLY valid JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    try:
        data = json.loads(response.choices[0].message.content)
        return float(data.get("score", 0.0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def evaluate_answer_relevance(
    question: str,
    answer: str,
    model: str = "llama3.2:3b",
) -> float:
    """Score how well the answer addresses the question."""
    response = ollama_client.chat.completions.create(
        model=model,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return ONLY valid JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    try:
        data = json.loads(response.choices[0].message.content)
        return float(data.get("score", 0.0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def evaluate_context_recall(
    context: str,
    ground_truth: str,
    model: str = "llama3.2:3b",
) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = ollama_client.chat.completions.create(
        model=model,
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return ONLY valid JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    try:
        data = json.loads(response.choices[0].message.content)
        return float(data.get("score", 0.0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def run_rag_eval(
    test_cases: list[dict],
    pipeline: RAGPipeline,
    model: str = "llama3.2:3b",
) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"], model=model)
        # Ambil teks chunk dari retriever untuk evaluasi context yang akurat
        retrieved_chunks = pipeline.retriever.retrieve(case["question"], k=pipeline.final_k)
        context = "\n\n".join(c.text for c in retrieved_chunks) if retrieved_chunks else "No context"

        faithfulness = evaluate_faithfulness(output["answer"], context, model=model)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"], model=model)
        context_recall = evaluate_context_recall(context, case["ground_truth"], model=model)

        results.append(
            RAGEvalResult(
                question=case["question"],
                answer=output["answer"],
                context=context,
                ground_truth=case["ground_truth"],
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_recall=context_recall,
            )
        )
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    print(f"\n{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(
            f"{metric:<22}"
            f"{sum(scores)/len(scores):>8.3f}"
            f"{min(scores):>8.3f}"
            f"{max(scores):>8.3f}"
        )
    print(f"\nTotal evaluated: {len(results)} questions")


# ── Contoh pengujian RAG Evaluation Framework ─────────────────────────────────
if __name__ == "__main__":
    indexer = RAGIndexer(
        collection_name="full_rag_demo",
        persist_dir="./Phase 4/Modul 15/rag_index",
    )
    retriever = RAGRetriever(indexer._collection)
    pipeline = RAGPipeline(indexer=indexer, retriever=retriever, final_k=2)

    test_cases = [
        {
            "question": "Apa saja tiga tahap utama dalam RAG?",
            "ground_truth": "Tiga tahap utama dalam RAG adalah Indexing, Retrieval, dan Generation.",
        },
        {
            "question": "Apa saja masalah paling umum pada sistem RAG?",
            "ground_truth": "Masalah paling umum pada RAG meliputi Retrieval failure, Context too long, Hallucination, dan Stale index.",
        },
    ]

    print("Running RAG Evaluation with local Ollama (llama3.2:3b)...")
    eval_results = run_rag_eval(test_cases, pipeline, model="llama3.2:3b")
    print_eval_report(eval_results)