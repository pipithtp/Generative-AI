import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.agent import extract_final_answer, extract_tool_calls, make_agent
from backend.memory import SQLiteSessionStore
from backend.models import QueryRequest, QueryResponse
from backend.tools import get_notes

load_dotenv()

store = SQLiteSessionStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent, app.state.checkpointer = make_agent()
    app.state.start_time = time.time()
    yield


app = FastAPI(title="Autonomous Agent API (Local Ollama)", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def log_interaction(session_id: str, query: str, answer: str, tool_calls: list[dict]) -> None:
    store.add_message(session_id, "user", query)
    store.add_message(session_id, "assistant", answer, tool_calls=tool_calls)


@app.post("/agent/query", response_model=QueryResponse)
async def agent_query(req: QueryRequest, bg: BackgroundTasks):
    start = time.perf_counter()
    agent = app.state.agent
    config = {"configurable": {"thread_id": req.session_id}}
    initial_state = {
        "messages": [{"role": "user", "content": req.query}],
        "iteration": 0,
        "session_id": req.session_id,
    }
    result = await asyncio.to_thread(agent.invoke, initial_state, config)
    answer = extract_final_answer(result["messages"])
    tools_used = extract_tool_calls(result["messages"])
    bg.add_task(log_interaction, req.session_id, req.query, answer, tools_used)
    return QueryResponse(
        answer=answer,
        tool_calls=tools_used,
        iterations=result["iteration"],
        session_id=req.session_id,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


async def run_agent_stream(query: str, session_id: str) -> AsyncGenerator[str, None]:
    agent = app.state.agent
    config = {"configurable": {"thread_id": session_id}}
    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "iteration": 0,
        "session_id": session_id,
    }
    async for event in agent.astream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            if node_name == "llm":
                for msg in node_output.get("messages", []):
                    if msg.get("tool_calls"):
                        for tc in msg["tool_calls"]:
                            fn = tc.get("function", {})
                            raw_args = fn.get("arguments", "{}")
                            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            yield f"data: {json.dumps({'type': 'tool_call', 'tool': fn.get('name'), 'input': parsed})}\n\n"
                    elif msg.get("content"):
                        yield f"data: {json.dumps({'type': 'thinking', 'text': msg['content'][:200]})}\n\n"
            elif node_name == "tools":
                for msg in node_output.get("messages", []):
                    yield f"data: {json.dumps({'type': 'tool_result', 'content': str(msg.get('content', ''))[:300]})}\n\n"

    final_state = agent.get_state(config)
    all_msgs = final_state.values.get("messages", [])
    answer = extract_final_answer(all_msgs)
    tools_used = extract_tool_calls(all_msgs)
    log_interaction(session_id, query, answer, tools_used)
    yield f"data: {json.dumps({'type': 'done', 'answer': answer})}\n\n"


@app.post("/agent/query/stream")
async def agent_stream(req: QueryRequest) -> StreamingResponse:
    return StreamingResponse(
        run_agent_stream(req.query, req.session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/agent/sessions/{session_id}/notes")
async def get_session_notes(session_id: str) -> dict:
    return {"session_id": session_id, "notes": get_notes(session_id)}


@app.get("/health")
async def health():
    return {"status": "ok", "uptime_s": round(time.time() - app.state.start_time, 1)}


if __name__ == "__main__":
    print("=== Test 5: backend/main.py (FastAPI Health & Agent Endpoint) ===")
    with TestClient(app) as client:
        print("1. GET /health:", client.get("/health").json())
        r = client.post("/agent/query", json={"query": "What is today's date and time?", "session_id": "test_api"})
        print("2. POST /agent/query:", r.json())
