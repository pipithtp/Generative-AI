import sqlite3, time
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "cost_attribution.db"

# Harga simulasi per 1.000 token (USD)
MODEL_RATES_PER_1K = {
    "qwen2.5:3b": {"input": 0.0005, "output": 0.0015},
    "llama3.2:3b": {"input": 0.0004, "output": 0.0012},
    "gpt-4o": {"input": 0.0050, "output": 0.0150},
}

class CostTracker:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """CREATE TABLE IF NOT EXISTS token_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INT NOT NULL,
                output_tokens INT NOT NULL,
                cost_usd REAL NOT NULL,
                day_str TEXT NOT NULL,
                ts REAL NOT NULL
            )"""
        )
        conn.commit()
        conn.close()

    def record(self, session_id: str, model: str, input_tokens: int, output_tokens: int, ts_override: float | None = None) -> float:
        rates = MODEL_RATES_PER_1K.get(model, {"input": 0.001, "output": 0.002})
        cost = round((input_tokens / 1000.0) * rates["input"] + (output_tokens / 1000.0) * rates["output"], 6)
        now = ts_override or time.time()
        day_str = time.strftime("%Y-%m-%d", time.gmtime(now))
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO token_usage (session_id, model, input_tokens, output_tokens, cost_usd, day_str, ts) VALUES (?,?,?,?,?,?,?)",
            (session_id, model, input_tokens, output_tokens, cost, day_str, now),
        )
        conn.commit()
        conn.close()
        return cost

    def get_session_cost(self, session_id: str) -> dict:
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), COALESCE(SUM(cost_usd),0) FROM token_usage WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        conn.close()
        return {
            "session_id": session_id,
            "calls": row[0],
            "total_input_tokens": row[1],
            "total_output_tokens": row[2],
            "total_cost_usd": round(row[3], 6),
        }

    def get_daily_costs(self, days: int = 30) -> list[dict]:
        cutoff = time.time() - (days * 86400)
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT day_str, COUNT(*), SUM(input_tokens + output_tokens), SUM(cost_usd) FROM token_usage WHERE ts >= ? GROUP BY day_str ORDER BY day_str DESC",
            (cutoff,),
        ).fetchall()
        conn.close()
        return [{"date": r[0], "calls": r[1], "total_tokens": r[2], "total_cost_usd": round(r[3], 6)} for r in rows]

app = FastAPI(title="20.8 Ex 4 - Cost Attribution System")
tracker = CostTracker()

@app.get("/analytics/cost")
async def session_cost(session_id: str = Query(...)):
    return tracker.get_session_cost(session_id)

@app.get("/analytics/cost/daily")
async def daily_cost():
    return {"days": 30, "daily_totals": tracker.get_daily_costs(30)}

if __name__ == "__main__":
    print("=== 20.8 Exercise 4: Cost Attribution Endpoints ===")
    tracker.record("sess_pipit_01", "qwen2.5:3b", 420, 180)
    tracker.record("sess_pipit_01", "llama3.2:3b", 300, 150)
    with TestClient(app) as client:
        print("1. GET /analytics/cost?session_id=sess_pipit_01:", client.get("/analytics/cost", params={"session_id": "sess_pipit_01"}).json())
        print("2. GET /analytics/cost/daily:", client.get("/analytics/cost/daily").json())
