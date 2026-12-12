import logging
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from prometheus_fastapi_instrumentator import Instrumentator

from src.config import ALLOWED_ORIGINS, APP_VERSION, OLLAMA_API_KEY, OLLAMA_BASE_URL
from src.routers import chat, health, rag
from src.services.store import ConversationStore

log = logging.getLogger("ai_backend")
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: inisialisasi client Ollama lokal & SQLite ConversationStore
    app.state.ollama = AsyncOpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)
    app.state.conversation_store = ConversationStore()
    app.state.start_time = time.time()
    app.state.requests_total = 0
    app.state.requests_errored = 0
    app.state.tokens_total = 0
    log.info("GenAI Backend API started (Ollama: %s)", OLLAMA_BASE_URL)
    yield
    # Shutdown: tutup koneksi HTTP client dengan bersih
    await app.state.ollama.close()
    log.info("GenAI Backend API shut down cleanly")


app = FastAPI(
    title="GenAI Backend API (Local Ollama)",
    version=APP_VERSION,
    description="Production API for LLM-powered Chat, Streaming SSE, RAG, and Session Memory",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "X-API-Key", "Content-Type"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    app.state.requests_errored = getattr(app.state, "requests_errored", 0) + 1
    log.error("Unhandled exception", exc_info=exc, extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ── Prometheus Metrics (Exercise 3: expose at /metrics) ───────────────────────
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)

# ── Include routers ───────────────────────────────────────────────────────────
app.include_router(chat.router, prefix="/v1", tags=["chat"])
app.include_router(rag.router, prefix="/v1", tags=["rag"])
app.include_router(health.router, tags=["ops"])