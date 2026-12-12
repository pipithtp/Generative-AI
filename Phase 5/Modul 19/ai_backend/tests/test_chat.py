import json
import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from src.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] in ("ok", "degraded")


def test_chat_missing_auth():
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
        assert response.status_code == 401  # Missing X-API-Key header


def test_chat_invalid_model():
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
        )
        assert response.status_code == 422  # Pydantic validation error


def test_embed_endpoint_and_validation():
    with TestClient(app) as client:
        # Validasi max 100 teks
        too_many = client.post(
            "/v1/embed",
            headers={"X-API-Key": "dev-key-123"},
            json={"texts": ["halo"] * 101},
        )
        assert too_many.status_code == 422

        # Embedding lokal Ollama
        ok = client.post(
            "/v1/embed",
            headers={"X-API-Key": "dev-key-123"},
            json={"texts": ["Modul 19 FastAPI Backend", "Local RAG dengan Ollama"]},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["count"] == 2
        assert len(body["embeddings"]) == 2
        assert isinstance(body["embeddings"][0][0], float)


def test_session_persistence():
    with TestClient(app) as client:
        session_id = "test_session_pipit_01"
        res = client.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={
                "messages": [{"role": "user", "content": "Balas dengan satu kata: Halo"}],
                "model": "qwen2.5:3b",
                "session_id": session_id,
            },
        )
        assert res.status_code == 200

        hist = client.get(
            f"/v1/sessions/{session_id}",
            headers={"X-API-Key": "dev-key-123"},
        )
        assert hist.status_code == 200
        assert hist.json()["count"] >= 2


def test_prometheus_metrics():
    with TestClient(app) as client:
        res = client.get("/metrics")
        assert res.status_code == 200
        text = res.text
        assert "http_requests_total" in text
        assert "http_request_duration_seconds" in text
        assert "llm_tokens_total" in text


# ── Exercise 4: Integration test untuk SSE streaming dengan httpx.AsyncClient ─
@pytest.mark.asyncio
async def test_chat_stream_sse():
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            events = []
            async with ac.stream(
                "POST",
                "/v1/chat/stream",
                headers={"X-API-Key": "dev-key-123"},
                json={
                    "messages": [{"role": "user", "content": "Count from 1 to 3."}],
                    "model": "qwen2.5:3b",
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    # (a) Verifikasi setiap chunk mengikuti format SSE "data: {...}"
                    assert line.startswith("data: ")
                    payload = json.loads(line.removeprefix("data: "))
                    events.append(payload)

            # (b) Verifikasi event terakhir adalah "done"
            assert len(events) >= 2
            done_event = events[-1]
            assert done_event["type"] == "done"

            # (c) Verifikasi total token pada event done bernilai positif
            total_tokens = done_event["input_tokens"] + done_event["output_tokens"]
            assert total_tokens > 0