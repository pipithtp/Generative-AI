import json
from pathlib import Path
from typing import Callable
from m20_4_llm_as_judge import RAGEvalCase, run_eval_suite

BASE_DIR = Path(__file__).resolve().parent

class RegressionSuite:
    def __init__(self, baseline_path: str = str(BASE_DIR / "baselines" / "eval_baseline.json")):
        self.baseline_path = Path(baseline_path)
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text(encoding="utf-8"))
        return {}

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(self, current: dict, threshold: float = 0.05) -> list[dict]:
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append({
                    "metric": metric,
                    "baseline": baseline_score,
                    "current": current_score,
                    "drop": round(drop, 4),
                })
        return regressions

def run_regression_check(pipeline_fn: Callable[[str], dict], test_cases: list[dict], suite: RegressionSuite) -> bool:
    eval_cases = []
    for tc in test_cases:
        result = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(RAGEvalCase(
            question=tc["question"],
            context=context or tc.get("context", ""),
            answer=result.get("answer", ""),
            ground_truth=tc["ground_truth"],
        ))
    current_results = run_eval_suite(eval_cases)
    if not suite._baseline:
        suite.save_baseline(current_results)
    regressions = suite.compare_to_baseline(current_results)
    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  {r['metric']}: {r['baseline']:.3f} -> {r['current']:.3f} (drop: {r['drop']:.3f})")
        return False
    print(f"No regressions. Scores: {current_results['summary']}")
    return True

if __name__ == "__main__":
    print("=== 20.5 Automated Regression Testing ===")
    def mock_rag_pipeline(q: str) -> dict:
        return {
            "answer": "ChromaDB menyimpan vector embeddings untuk pencarian kemiripan semantik.",
            "sources": [{"text": "ChromaDB adalah vector database lokal yang menyimpan embeddings untuk pencarian semantik."}],
        }

    tests = [{
        "question": "Apa kegunaan ChromaDB?",
        "context": "ChromaDB adalah vector database lokal yang menyimpan embeddings untuk pencarian semantik.",
        "ground_truth": "Menyimpan vector embeddings.",
    }]
    suite = RegressionSuite()
    passed = run_regression_check(mock_rag_pipeline, tests, suite)
    print("Regression Check Passed:", passed)
