from dataclasses import dataclass, field
import pathlib
import numpy as np
import pandas as pd

OUT_DIR = pathlib.Path(__file__).resolve().parent / "Output"
OUT_DIR.mkdir(exist_ok=True)


@dataclass
class EvalResult:
    prompt: str
    model: str
    response: str
    latency_ms: float
    score: float = field(default=0.0)


def mock_llm_call(prompt: str, model: str) -> tuple[str, float]:
    """Simulate an LLM call. Returns (response, latency_ms)."""
    rng = np.random.default_rng(abs(hash(prompt + model)) % 2**31)
    latency = float(rng.uniform(300, 700))
    response = f"[{model}] Answer to: {prompt[:30]} (covers attention, retrieval, generation, training, weights, model)"
    return response, latency


def score_response(response: str, expected_keywords: list[str]) -> float:
    """Simple keyword-based scorer (0.0 - 1.0)."""
    found = sum(1 for kw in expected_keywords if kw.lower() in response.lower())
    return found / len(expected_keywords) if expected_keywords else 0.0


if __name__ == "__main__":
    print("=== 5.3 Mini Project - Model Evaluation Pipeline ===")
    prompts = [
        ("What is a transformer?", ["attention", "model"]),
        ("Define RAG", ["retrieval", "generation"]),
        ("What is fine-tuning?", ["training", "weights"]),
    ]
    models = ["qwen2.5:3b", "llama3.2:3b"]
    results: list[EvalResult] = []

    for prompt, keywords in prompts:
        for model in models:
            response, latency = mock_llm_call(prompt, model)
            score = score_response(response, keywords)
            results.append(EvalResult(prompt, model, response, latency, score))

    df = pd.DataFrame([vars(r) for r in results])
    summary = df.groupby("model").agg(
        avg_score=("score", "mean"),
        avg_latency=("latency_ms", "mean"),
    ).round(3)
    print(summary)

    csv_out = OUT_DIR / "eval_results.csv"
    df.to_csv(csv_out, index=False)
    print(f"Saved results to: {csv_out}")
