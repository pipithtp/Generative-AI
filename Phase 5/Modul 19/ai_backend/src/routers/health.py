import time
from fastapi import APIRouter, Request
from src.config import APP_VERSION
from src.models.responses import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(time.time() - req.app.state.start_time, 1)
    checks: dict = {}

    try:
        await req.app.state.ollama.models.list()
        checks["ollama"] = "ok"
    except Exception as e:
        checks["ollama"] = f"error: {e}"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=APP_VERSION,
        checks=checks,
    )


@router.get("/status")
async def status_summary(req: Request) -> dict:
    """Ringkasan JSON internal (endpoint /metrics ditangani otomatis oleh Prometheus Instrumentator)."""
    return {
        "uptime_seconds": round(time.time() - req.app.state.start_time, 1),
        "requests_total": getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total": getattr(req.app.state, "tokens_total", 0),
    }