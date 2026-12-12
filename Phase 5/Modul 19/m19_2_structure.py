print("=== 19.2 Application Structure ===")
print("""
ai_backend/
??? src/
?   ??? main.py          <- FastAPI app, middleware, lifespan
?   ??? routers/         <- chat.py, rag.py, health.py
?   ??? models/          <- requests.py, responses.py
?   ??? services/        <- store.py (SQLite & Prometheus)
?   ??? middleware/      <- auth.py, rate_limit.py
??? tests/               <- test_chat.py
""")
