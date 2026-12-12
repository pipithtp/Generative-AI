import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi.testclient import TestClient
from src.main import app

print("=== 19.3 Core Application (Lifespan, CORS & Timing Header) ===")
with TestClient(app) as client:
    res = client.get("/health")
    print("Status Code :", res.status_code)
    print("Timing Header (X-Process-Time-Ms):", res.headers.get("X-Process-Time-Ms"), "ms")
    print("Response Body:", res.json())
