import json
import sqlite3
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "sessions.db"


class SQLiteSessionStore:
    """Persistent SQLite storage for agent messages and saved notes."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_json TEXT,
                    ts REAL NOT NULL
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS session_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    ts REAL NOT NULL
                )"""
            )
            conn.commit()

    def add_message(self, session_id: str, role: str, content: str, tool_calls: list[dict] | None = None) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO session_messages (session_id, role, content, tool_calls_json, ts) VALUES (?,?,?,?,?)",
                (session_id, role, content, json.dumps(tool_calls or []), time.time()),
            )
            conn.commit()

    def get_messages(self, session_id: str) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT role, content, tool_calls_json, ts FROM session_messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [
            {"role": r[0], "content": r[1], "tool_calls": json.loads(r[2] or "[]"), "ts": r[3]}
            for r in rows
        ]

    def save_note(self, session_id: str, title: str, content: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO session_notes (session_id, title, content, ts) VALUES (?,?,?,?)",
                (session_id, title, content, time.time()),
            )
            conn.commit()

    def get_notes(self, session_id: str) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT title, content, ts FROM session_notes WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [{"title": r[0], "content": r[1], "ts": r[2]} for r in rows]


if __name__ == "__main__":
    print("=== Test 2: backend/memory.py (SQLite Session Persistence) ===")
    store = SQLiteSessionStore()
    store.add_message("demo_p02", "user", "Hitung bunga majemuk $10,000 selama 20 tahun.")
    store.save_note("demo_p02", "Hasil Bunga Majemuk", "$38,696.84")
    print("Messages tersimpan:", store.get_messages("demo_p02"))
    print("Notes tersimpan   :", store.get_notes("demo_p02"))
