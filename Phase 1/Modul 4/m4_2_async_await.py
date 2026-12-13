import asyncio
import time
import httpx


async def fetch_json(client: httpx.AsyncClient, url: str) -> dict:
    """Fetch a URL asynchronously and return JSON."""
    response = await client.get(url, timeout=10.0)
    response.raise_for_status()
    return response.json()


async def fetch_multiple(urls: list[str]) -> list[dict]:
    """Fetch all URLs concurrently."""
    async with httpx.AsyncClient() as client:
        tasks = [fetch_json(client, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [r for r in results if not isinstance(r, Exception)]


async def call_model_mock(model: str, prompt: str) -> dict:
    """Simulate calling an LLM API concurrently."""
    await asyncio.sleep(0.05)
    return {
        "model": model,
        "response": f"[{model}] Answer to: {prompt[:30]}",
        "tokens": 42,
    }


async def compare_models(prompt: str, models: list[str]) -> list[dict]:
    """Call multiple models in parallel and return all responses."""
    tasks = [call_model_mock(m, prompt) for m in models]
    results = await asyncio.gather(*tasks)
    return list(results)


async def main() -> None:
    print("=== 4.2 Async/Await with httpx & Parallel LLM Calls ===")
    t0 = time.perf_counter()
    urls = [f"https://jsonplaceholder.typicode.com/posts/{i}" for i in range(1, 4)]
    posts = await fetch_multiple(urls)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"Fetched {len(posts)} posts concurrently in {elapsed_ms:.0f}ms:")
    for post in posts:
        print(f" - Post {post['id']}: {post['title'][:45]}")

    print("Comparing models in parallel:")
    responses = await compare_models(
        "What is RAG?",
        ["qwen2.5:3b", "llama3.2:3b", "nomic-embed-text"],
    )
    for r in responses:
        print(f" - {r['model']}: {r['response']}")


if __name__ == "__main__":
    asyncio.run(main())
