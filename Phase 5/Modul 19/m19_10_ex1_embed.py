import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi.testclient import TestClient
from src.main import app

print("=== 19.10 Exercise 1: /v1/embed Endpoint ===")
with TestClient(app) as client:
    res = client.post(
        "/v1/embed",
        headers={"X-API-Key": "dev-key-123"},
        json={"texts": ["Belajar FastAPI", "Embedding lokal dengan nomic-embed-text"]}
    )
    data = res.json()
    print("Status:", res.status_code, "| Count:", data["count"], "| Dimensi vektor:", len(data["embeddings"][0]), "| Latency:", data["latency_ms"], "ms")
