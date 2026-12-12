import sys, json
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi.testclient import TestClient
from src.main import app

print("=== 19.5 Chat & SSE Streaming Endpoint ===")
with TestClient(app) as client:
    res = client.post(
        "/v1/chat",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "Sebutkan 3 buah warna dalam bahasa Indonesia."}], "model": "qwen2.5:3b"}
    )
    print("1. Sync /v1/chat:", res.json())

    print("2. Stream /v1/chat/stream (SSE):")
    with client.stream(
        "POST",
        "/v1/chat/stream",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "Hitung 1 sampai 3."}], "model": "qwen2.5:3b", "stream": True}
    ) as r:
        for line in r.iter_lines():
            if line:
                print("  ", line)
