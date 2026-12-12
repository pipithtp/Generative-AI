import json, os, sqlite3, time
from pathlib import Path
from m20_4_llm_as_judge import RAGEvalCase, run_eval_suite

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nightly_conversations.db"

def seed_sqlite_conversations(n: int = 5) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY, question TEXT, context TEXT, answer TEXT, ground_truth TEXT)")
    count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    if count == 0:
        sample = (
            "Apa itu FastAPI?",
            "FastAPI adalah framework Python modern berbasis async.",
            "FastAPI adalah web framework Python berbasis async.",
            "Framework Python berbasis async.",
        )
        conn.executemany("INSERT INTO conversations (question, context, answer, ground_truth) VALUES (?,?,?,?)", [sample] * n)
        conn.commit()
    conn.close()

def send_slack_alert(webhook_url: str, summary: dict) -> None:
    payload = {"text": f"?? Nightly Eval Alert! Score dropped below 0.75: {json.dumps(summary)}"}
    if not webhook_url:
        print("[MOCK SLACK WEBHOOK]", json.dumps(payload))
        return
    import httpx
    httpx.post(webhook_url, json=payload, timeout=5.0)

def run_nightly_eval(limit: int = 5) -> dict:
    seed_sqlite_conversations(limit)
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT question, context, answer, ground_truth FROM conversations LIMIT ?", (limit,)).fetchall()
    conn.close()

    cases = [RAGEvalCase(*r) for r in rows]
    report = run_eval_suite(cases)

    out_dir = BASE_DIR / "eval_reports"
    out_dir.mkdir(exist_ok=True)
    dated_file = out_dir / f"eval_{time.strftime('%Y-%m-%d')}.json"
    dated_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved nightly report to {dated_file}")

    summary = report["summary"]
    if any(summary[m] < 0.75 for m in ("faithfulness", "answer_relevance", "hallucination")):
        send_slack_alert(os.environ.get("SLACK_WEBHOOK_URL", ""), summary)
    return report

if __name__ == "__main__":
    print("=== 20.8 Exercise 2: Automated Nightly Evaluation Job ===")
    res = run_nightly_eval(limit=3)
    print("Summary:", res["summary"])
