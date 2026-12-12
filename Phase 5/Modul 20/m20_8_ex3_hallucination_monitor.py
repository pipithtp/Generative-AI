import random, sqlite3, time
from pathlib import Path
from fastapi import FastAPI
from fastapi.testclient import TestClient
from m20_4_llm_as_judge import eval_hallucination

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "hallucination_monitor.db"

class HallucinationMonitor:
    def __init__(self, sample_rate: float = 0.10, db_path: Path = DB_PATH):
        self.sample_rate = sample_rate
        self.db_path = db_path
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE IF NOT EXISTS checks (id INTEGER PRIMARY KEY, score REAL, hallucinated INT, reasoning TEXT, ts REAL)")
        conn.commit()
        conn.close()

    def maybe_evaluate(self, context: str, answer: str, force_sample: bool = False) -> dict | None:
        if not force_sample and random.random() > self.sample_rate:
            return None
        res = eval_hallucination(answer, context)
        is_hallucinated = 1 if res.score < 0.7 else 0
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO checks (score, hallucinated, reasoning, ts) VALUES (?,?,?,?)",
            (res.score, is_hallucinated, res.reasoning, time.time()),
        )
        conn.commit()
        conn.close()
        return {"score": res.score, "hallucinated": bool(is_hallucinated), "reasoning": res.reasoning}

    def get_7day_rate(self) -> dict:
        cutoff = time.time() - (7 * 86400)
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute("SELECT hallucinated FROM checks WHERE ts >= ?", (cutoff,)).fetchall()
        conn.close()
        total = len(rows)
        hallucinated_count = sum(r[0] for r in rows)
        rate = round(hallucinated_count / total, 4) if total > 0 else 0.0
        return {"window_days": 7, "samples_evaluated": total, "hallucinations_detected": hallucinated_count, "hallucination_rate": rate}

app = FastAPI(title="20.8 Ex 3 - Hallucination Monitor")
monitor = HallucinationMonitor(sample_rate=0.10)

@app.get("/monitoring/hallucination-rate")
async def hallucination_rate():
    return monitor.get_7day_rate()

if __name__ == "__main__":
    print("=== 20.8 Exercise 3: HallucinationMonitor & /monitoring/hallucination-rate ===")
    s1 = monitor.maybe_evaluate("Python dibuat oleh Guido van Rossum pada 1991.", "Python dibuat oleh Guido van Rossum.", force_sample=True)
    s2 = monitor.maybe_evaluate("Python dibuat oleh Guido van Rossum pada 1991.", "Python dibuat oleh Elon Musk pada 2020.", force_sample=True)
    print("Sample 1 (Valid):", s1)
    print("Sample 2 (Hallucinated):", s2)
    with TestClient(app) as client:
        print("Endpoint GET /monitoring/hallucination-rate:", client.get("/monitoring/hallucination-rate").json())
