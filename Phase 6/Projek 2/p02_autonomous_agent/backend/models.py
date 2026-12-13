from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default="default", max_length=128)
    model: str = Field(default="qwen2.5:3b")


class QueryResponse(BaseModel):
    answer: str
    tool_calls: list[dict]
    iterations: int
    session_id: str
    latency_ms: float


if __name__ == "__main__":
    print("=== Test 1: backend/models.py (Pydantic Validation) ===")
    req = QueryRequest(query="Hitung 15% dari 47832", session_id="sesi_pipit")
    print("Valid QueryRequest :", req.model_dump())
    res = QueryResponse(
        answer="15% dari 47,832 adalah 7174.8",
        tool_calls=[{"tool": "calculator", "input": {"expression": "0.15 * 47832"}}],
        iterations=2,
        session_id="sesi_pipit",
        latency_ms=320.5,
    )
    print("Valid QueryResponse:", res.model_dump())
