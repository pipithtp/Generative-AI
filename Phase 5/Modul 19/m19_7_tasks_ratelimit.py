import asyncio, sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from fastapi import HTTPException
from src.middleware.rate_limit import RateLimiter
from src.services.store import log_to_db

print("=== 19.7 Background Tasks & Rate Limiter ===")
log_to_db("sess_demo_19_7", "Apa itu FastAPI?", "FastAPI adalah web framework Python.", 18, 15.2)
print("1. Background SQLite log berhasil ditulis ke ai_backend/data/interactions.db")

async def test_limiter():
    limiter = RateLimiter(requests_per_minute=2)
    for i in range(1, 4):
        try:
            await limiter.check("dev-key-123")
            print(f"2. Request #{i}: ALLOWED")
        except HTTPException as e:
            print(f"2. Request #{i}: BLOCKED -> HTTP {e.status_code} ({e.detail})")

asyncio.run(test_limiter())
