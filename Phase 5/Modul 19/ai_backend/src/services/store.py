import sqlite3
import time
from prometheus_client import Counter
from src.config import SQLITE_DB_PATH

# Custom Prometheus metric (Exercise 3)
LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Total LLM tokens processed across chat and RAG endpoints",
    ["model", "token_type"],
)


def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float) -> None:
    """Write interaction log to SQLite in a background thread (non-blocking)."""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS logs (
            session_id TEXT,
            query TEXT,
            response TEXT,
            tokens INT,
            latency_ms REAL,
            ts REAL
        )"""
    )
    conn.execute(
        "INSERT INTO logs VALUES (?,?,?,?,?,?)",
        (session_id or "anonymous", query, response[:500], tokens, latency_ms, time.time()),
    )
    conn.commit()
    conn.close()


class ConversationStore:
    """SQLite-backed conversation persistence (Exercise 2)."""

    def __init__(self, db_path: str = SQLITE_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """CREATE TABLE IF NOT EXISTS session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT DEFAULT 'chat',
                ts REAL NOT NULL
            )"""
        )
        conn.commit()
        conn.close()

    def append_messages(self, session_id: str, messages: list[dict], source: str = "chat") -> None:
        if not session_id:
            return
        conn = sqlite3.connect(self.db_path)
        now = time.time()
        conn.executemany(
            "INSERT INTO session_messages (session_id, role, content, source, ts) VALUES (?,?,?,?,?)",
            [(session_id, m["role"], m["content"], source, now) for m in messages],
        )
        conn.commit()
        conn.close()

    def get_session(self, session_id: str) -> list[dict]:
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT role, content, source, ts FROM session_messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        conn.close()
        return [{"role": r[0], "content": r[1], "source": r[2], "timestamp": r[3]} for r in rows]