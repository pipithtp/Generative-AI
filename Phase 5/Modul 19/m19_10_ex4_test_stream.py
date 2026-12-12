import asyncio, json, sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from httpx import ASGITransport, AsyncClient
from src.main import app

async def run_stream_check():
    print("=== 19.10 Exercise 4: Async SSE Stream Verification ===")
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            events = []
            async with ac.stream(
                "POST",
                "/v1/chat/stream",
                headers={"X-API-Key": "dev-key-123"},
                json={"messages": [{"role": "user", "content": "Sebutkan angka 1, 2, 3."}], "stream": True}
            ) as resp:
                async for line in resp.aiter_lines():
                    if line:
                        assert line.startswith("data: ")
                        events.append(json.loads(line.removeprefix("data: ")))
            done = events[-1]
            print("Total SSE events diterima:", len(events))
            print("Event terakhir (done):", done)
            print("Total token positif?:", (done["input_tokens"] + done["output_tokens"]) > 0)

if __name__ == "__main__":
    asyncio.run(run_stream_check())
