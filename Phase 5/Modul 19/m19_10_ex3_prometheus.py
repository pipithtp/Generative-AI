import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi.testclient import TestClient
from src.main import app

print("=== 19.10 Exercise 3: Prometheus /metrics & llm_tokens_total ===")
with TestClient(app) as client:
    client.post(
        "/v1/chat",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "Halo!"}]}
    )
    metrics_text = client.get("/metrics").text
    for line in metrics_text.splitlines():
        if any(k in line for k in ("http_requests_total", "llm_tokens_total")) and not line.startswith("#"):
            print(line)
