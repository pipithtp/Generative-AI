import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi.testclient import TestClient
from src.main import app

print("=== 19.8 Health & Status Endpoints ===")
with TestClient(app) as client:
    print("1. GET /health :", client.get("/health").json())
    print("2. GET /status :", client.get("/status").json())
