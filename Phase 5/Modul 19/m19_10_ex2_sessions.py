import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi.testclient import TestClient
from src.main import app

print("=== 19.10 Exercise 2: SQLite ConversationStore & GET /v1/sessions/{id} ===")
with TestClient(app) as client:
    sid = "sesi_pipit_modul19"
    client.post(
        "/v1/chat",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "Halo, namaku Pipit."}], "session_id": sid}
    )
    hist = client.get(f"/v1/sessions/{sid}", headers={"X-API-Key": "dev-key-123"}).json()
    print("Session ID:", hist["session_id"], "| Total Pesan Tersimpan:", hist["count"])
    for m in hist["messages"]:
        print(f" - [{m['role']}]: {m['content'][:80]}")
