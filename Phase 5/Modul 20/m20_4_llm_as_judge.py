import json
from dataclasses import dataclass
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
JUDGE_MODEL = "qwen2.5:3b"

@dataclass
class EvalScore:
    score: float
    reasoning: str
    passed: bool

def judge(system: str, user: str) -> EvalScore:
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    score = float(data.get("score", 0.0))
    return EvalScore(score=score, reasoning=data.get("reasoning", ""), passed=score >= 0.7)

def eval_faithfulness(answer: str, context: str) -> EvalScore:
    return judge(
        system='Score whether the answer is fully grounded in the context. 1.0 = every claim supported, 0.0 = contradicts/ignores context. Return JSON: {"score": float, "reasoning": "one sentence"}',
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )

def eval_answer_relevance(question: str, answer: str) -> EvalScore:
    return judge(
        system='Score how well the answer addresses the question. 1.0 = completely and directly answers, 0.0 = irrelevant. Return JSON: {"score": float, "reasoning": "one sentence"}',
        user=f"Question: {question}\n\nAnswer: {answer}",
    )

def eval_hallucination(answer: str, context: str) -> EvalScore:
    return judge(
        system='Check whether the answer introduces facts NOT present in the context. 1.0 = no hallucination detected, 0.0 = clear hallucination found. Return JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": []}',
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )

def eval_conciseness(question: str, answer: str, ideal_words: int = 30) -> EvalScore:
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)
    llm_score = judge(
        system=f'Score conciseness (ideal ~{ideal_words} words). 1.0 = concise, 0.0 = verbose. Return JSON: {{"score": float, "reasoning": "one sentence"}}',
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(score=round(combined, 3), reasoning=llm_score.reasoning, passed=combined >= 0.7)

@dataclass
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str

def run_eval_suite(cases: list[RAGEvalCase]) -> dict:
    results = []
    for case in cases:
        results.append({
            "question": case.question,
            "faithfulness": eval_faithfulness(case.answer, case.context).score,
            "answer_relevance": eval_answer_relevance(case.question, case.answer).score,
            "hallucination": eval_hallucination(case.answer, case.context).score,
        })
    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    summary = {m: round(sum(r[m] for r in results) / len(results), 4) for m in metrics}
    summary["n"] = len(results)
    return {"summary": summary, "results": results}

if __name__ == "__main__":
    print("=== 20.4 LLM-as-Judge Evaluation (Local Ollama) ===")
    cases = [
        RAGEvalCase(
            question="Apa fungsi FastAPI?",
            context="FastAPI adalah web framework Python modern untuk membangun API berbasis async dan Pydantic.",
            answer="FastAPI adalah web framework Python untuk membangun API.",
            ground_truth="Web framework Python untuk membangun API.",
        ),
        RAGEvalCase(
            question="Berapa harga langganan Ollama?",
            context="Ollama adalah tool open-source gratis untuk menjalankan model LLM secara lokal di komputer.",
            answer="Ollama gratis karena merupakan tool open-source lokal.",
            ground_truth="Gratis (open-source).",
        ),
    ]
    report = run_eval_suite(cases)
    print(json.dumps(report, indent=2))
