from collections import defaultdict
import csv
import json
import pathlib

OUT_DIR = pathlib.Path(__file__).resolve().parent / "Output"
OUT_DIR.mkdir(exist_ok=True)


def demo_text_files() -> None:
    print("--- 1. Text Files (pathlib) ---")
    data_dir = OUT_DIR / "data"
    data_dir.mkdir(exist_ok=True)

    template = """You are a {role}.
Answer the following question concisely.

Question: {question}"""

    template_file = data_dir / "qa_prompt.txt"
    template_file.write_text(template, encoding="utf-8")

    loaded = template_file.read_text(encoding="utf-8")
    filled = loaded.format(role="Python tutor", question="What is a generator?")
    print(filled)

    for f in data_dir.glob("*.txt"):
        print(f"File: {f.name} ({f.stat().st_size} bytes)")


def demo_json() -> None:
    print("--- 2. JSON Evaluation Results ---")
    results = {
        "model": "qwen2.5:3b",
        "benchmark": "MMLU",
        "scores": {"science": 0.91, "math": 0.88, "history": 0.85},
        "total_samples": 14042,
        "timestamp": "2026-12-13T09:30:00Z",
    }
    out = OUT_DIR / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    data = json.loads(out.read_text(encoding="utf-8"))
    avg = sum(data["scores"].values()) / len(data["scores"])
    print(f"Model        : {data['model']}")
    print(f"Average score: {avg:.2%}")


def demo_csv() -> None:
    print("--- 3. CSV Latency Aggregation ---")
    rows = [
        {"prompt": "What is RAG?", "model": "qwen2.5:3b", "tokens": 312, "latency_ms": 410},
        {"prompt": "Explain embeddings", "model": "qwen2.5:3b", "tokens": 498, "latency_ms": 580},
        {"prompt": "What is RAG?", "model": "llama3.2:3b", "tokens": 287, "latency_ms": 360},
    ]
    csv_file = OUT_DIR / "eval.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "model", "tokens", "latency_ms"])
        writer.writeheader()
        writer.writerows(rows)

    model_latencies: dict[str, list[float]] = defaultdict(list)
    with csv_file.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model_latencies[row["model"]].append(float(row["latency_ms"]))

    for model, latencies in model_latencies.items():
        avg = sum(latencies) / len(latencies)
        print(f"{model}: avg latency {avg:.0f}ms")


if __name__ == "__main__":
    print("=== 4.1 Working with Files (Text, JSON, CSV) ===")
    demo_text_files()
    demo_json()
    demo_csv()
