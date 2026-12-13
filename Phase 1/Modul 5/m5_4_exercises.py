import pathlib
import re
import numpy as np
import pandas as pd

OUT_DIR = pathlib.Path(__file__).resolve().parent / "Output"
OUT_DIR.mkdir(exist_ok=True)


# Exercise 1: Benchmark CSV analysis (20+ rows, 4 models)
def exercise_1_benchmark_csv() -> None:
    print("--- Exercise 1: LLM Benchmark CSV Analysis ---")
    rng = np.random.default_rng(seed=101)
    models = ["qwen2.5:3b", "llama3.2:3b", "claude-sonnet-4-5", "gpt-4o"]
    tasks = ["qa", "coding", "summarisation", "reasoning", "extraction"]

    rows = []
    for m in models:
        base_score = {"qwen2.5:3b": 0.78, "llama3.2:3b": 0.76, "claude-sonnet-4-5": 0.90, "gpt-4o": 0.89}[m]
        base_lat = {"qwen2.5:3b": 250, "llama3.2:3b": 220, "claude-sonnet-4-5": 540, "gpt-4o": 480}[m]
        for t in tasks:
            rows.append({
                "model": m,
                "task": t,
                "score": round(float(np.clip(base_score + rng.normal(0, 0.04), 0.0, 1.0)), 3),
                "latency_ms": round(float(base_lat + rng.normal(0, 35)), 1),
            })

    csv_path = OUT_DIR / "llm_benchmark_20.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path)
    mean_scores = df.groupby("model")["score"].mean().round(3)
    best_tasks = df.loc[df.groupby("model")["score"].idxmax()][["model", "task", "score"]]
    corr = df["score"].corr(df["latency_ms"])

    print("Mean score per model:")
    print(mean_scores)
    print("Best task per model:")
    print(best_tasks.to_string(index=False))
    print(f"Correlation (score vs latency_ms): {corr:.4f}")


# Exercise 2: L2-normalise embeddings matrix
def normalise_embeddings(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


# Exercise 3: Read folder of .txt files into DataFrame
def analyse_txt_folder(folder: pathlib.Path) -> pd.DataFrame:
    records = []
    for f in folder.glob("*.txt"):
        text = f.read_text(encoding="utf-8", errors="ignore")
        char_count = len(text)
        word_count = len(text.split())
        sentence_count = len(re.findall(r"[.!?]+", text))
        records.append({
            "filename": f.name,
            "char_count": char_count,
            "word_count": word_count,
            "sentence_count": sentence_count,
        })
    df = pd.DataFrame(records)
    return df.sort_values(by="word_count", ascending=False).reset_index(drop=True)


# Exercise 4: Pairwise cosine similarity matrix for 5 strings
def hash_embed(text: str, dim: int = 16) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float64)
    for token in text.lower().split():
        idx = abs(hash(token)) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def exercise_4_pairwise_similarity() -> None:
    print("--- Exercise 4: Pairwise Cosine Similarity Matrix ---")
    corpus = [
        "Retrieval augmented generation improves LLM accuracy",
        "LLM accuracy improves with retrieval augmented generation",
        "Python NumPy computes fast vector dot products",
        "Pandas DataFrames clean tabular evaluation datasets",
        "Vector search uses cosine similarity over embeddings",
    ]
    emb_matrix = np.vstack([hash_embed(doc) for doc in corpus])
    sim_matrix = emb_matrix @ emb_matrix.T
    print(np.round(sim_matrix, 3))

    # Mask diagonal to find highest distinct pair
    np.fill_diagonal(sim_matrix, -1.0)
    i, j = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)
    print(f"Most similar pair ({sim_matrix[i, j]:.4f}):")
    print(f" - [{i}] {corpus[i]}")
    print(f" - [{j}] {corpus[j]}")


if __name__ == "__main__":
    print("=== 5.4 Module 05 Exercises ===")
    exercise_1_benchmark_csv()

    print("--- Exercise 2: L2 Normalisation ---")
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((5, 8))
    normed = normalise_embeddings(mat)
    row_norms = np.linalg.norm(normed, axis=1)
    print("Row norms after L2 normalisation:", np.round(row_norms, 6))

    print("--- Exercise 3: Analyse Folder of .txt Files ---")
    txt_dir = OUT_DIR / "sample_txts"
    txt_dir.mkdir(exist_ok=True)
    (txt_dir / "short.txt").write_text("NumPy is fast.", encoding="utf-8")
    (txt_dir / "medium.txt").write_text("Pandas builds on NumPy. It handles tabular data easily.", encoding="utf-8")
    (txt_dir / "long.txt").write_text(
        "Vector databases store embeddings. Semantic search finds nearest neighbours. Cosine similarity measures angle.",
        encoding="utf-8",
    )
    print(analyse_txt_folder(txt_dir).to_string(index=False))

    exercise_4_pairwise_similarity()
