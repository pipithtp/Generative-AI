import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi.testclient import TestClient
from src.main import app

print("=== 19.6 RAG Endpoint (/v1/rag/index & /v1/rag/query) ===")
with TestClient(app) as client:
    idx_res = client.post(
        "/v1/rag/index",
        headers={"X-API-Key": "dev-key-123"},
        json={
            "collection_name": "modul19_demo",
            "documents": [
                {"text": "FastAPI adalah framework Python modern berbasis async dan Pydantic.", "metadata": {"source": "modul_19.pdf"}},
                {"text": "Ollama menjalankan model LLM lokal seperti qwen2.5:3b dan llama3.2:3b.", "metadata": {"source": "panduan_lokal.md"}}
            ]
        }
    )
    print("1. Index Result:", idx_res.json())

    q_res = client.post(
        "/v1/rag/query",
        headers={"X-API-Key": "dev-key-123"},
        json={"query": "Model LLM lokal apa yang dijalankan Ollama?", "collection_name": "modul19_demo", "k": 2}
    )
    print("2. Query Result:", q_res.json())
