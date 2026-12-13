import asyncio
import csv
from datetime import datetime, timezone
import json
import os
import pathlib
import threading
import time
import httpx

OUT_DIR = pathlib.Path(__file__).resolve().parent / "Output"
OUT_DIR.mkdir(exist_ok=True)


# Exercise 1: save_conversation & load_conversation
def save_conversation(history: list[dict], path: str | pathlib.Path) -> None:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(history, indent=2), encoding="utf-8")


def load_conversation(path: str | pathlib.Path) -> list[dict]:
    target = pathlib.Path(path)
    if not target.exists():
        return []
    return json.loads(target.read_text(encoding="utf-8"))


# Exercise 2: async compare_endpoints
async def compare_endpoints(urls: list[str]) -> list[tuple[str, int, float]]:
    async def probe(client: httpx.AsyncClient, url: str) -> tuple[str, int, float]:
        start = time.perf_counter()
        try:
            resp = await client.get(url, timeout=10.0)
            ms = round((time.perf_counter() - start) * 1000, 2)
            return (url, resp.status_code, ms)
        except Exception:
            ms = round((time.perf_counter() - start) * 1000, 2)
            return (url, 0, ms)

    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*(probe(client, u) for u in urls))
        return list(results)


# Exercise 3: Config loader (JSON + env var overrides)
def load_config_with_env(config_path: str | pathlib.Path, prefix: str = "APP_") -> dict:
    cfg = json.loads(pathlib.Path(config_path).read_text(encoding="utf-8"))
    for key, val in cfg.items():
        env_name = f"{prefix}{key.upper()}"
        if env_name in os.environ:
            raw = os.environ[env_name]
            if isinstance(val, int):
                cfg[key] = int(raw)
            elif isinstance(val, float):
                cfg[key] = float(raw)
            elif isinstance(val, bool):
                cfg[key] = raw.lower() in ("1", "true", "yes")
            else:
                cfg[key] = raw
    return cfg


# Exercise 4: Thread-safe CSV log writer
class LLMCallCSVLogger:
    FIELDNAMES = ["timestamp", "model", "input_tokens", "output_tokens", "latency_ms"]

    def __init__(self, csv_path: str | pathlib.Path):
        self.csv_path = pathlib.Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.FIELDNAMES).writeheader()

    def log_call(self, model: str, input_tokens: int, output_tokens: int, latency_ms: float) -> None:
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": round(latency_ms, 2),
        }
        with self._lock:
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.FIELDNAMES).writerow(row)


async def run_all_exercises() -> None:
    print("=== 4.4 Module 04 Exercises ===")

    # 1. Conversation JSON
    conv_file = OUT_DIR / "conversation_history.json"
    sample_history = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi Pipit! How can I help with Python File I/O?"},
    ]
    save_conversation(sample_history, conv_file)
    print("1. Loaded conversation:", load_conversation(conv_file))

    # 2. Compare endpoints
    urls = [
        "https://jsonplaceholder.typicode.com/posts/1",
        "https://jsonplaceholder.typicode.com/users/1",
    ]
    benchmarks = await compare_endpoints(urls)
    print("2. Endpoint benchmarks:", benchmarks)

    # 3. Config loader + env override
    cfg_file = OUT_DIR / "config.json"
    cfg_file.write_text(json.dumps({"model": "llama3.2:3b", "temperature": 0.7, "max_tokens": 512}, indent=2), encoding="utf-8")
    os.environ["APP_MODEL"] = "qwen2.5:3b"
    os.environ["APP_TEMPERATURE"] = "0.2"
    print("3. Merged config:", load_config_with_env(cfg_file))

    # 4. Thread-safe CSV logger
    log_csv = OUT_DIR / "llm_calls.csv"
    logger = LLMCallCSVLogger(log_csv)
    threads = [
        threading.Thread(target=logger.log_call, args=("qwen2.5:3b", 120 + i * 10, 64, 210.5 + i))
        for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"4. Thread-safe CSV logged {len(log_csv.read_text(encoding='utf-8').splitlines()) - 1} rows to {log_csv.name}")


if __name__ == "__main__":
    asyncio.run(run_all_exercises())
