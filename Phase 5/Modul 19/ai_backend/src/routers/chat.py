import json
import time
from typing import AsyncGenerator, Optional
from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import StreamingResponse
from src.middleware.rate_limit import rate_limit_dep
from src.models.requests import ChatRequest, EmbedRequest
from src.models.responses import ChatResponse, EmbedResponse, SessionHistoryResponse
from src.services.store import LLM_TOKENS_TOTAL, log_to_db

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(rate_limit_dep),
) -> ChatResponse:
    start = time.perf_counter()
    client = req.app.state.ollama
    store = req.app.state.conversation_store

    # Muat riwayat sesi sebelumnya jika session_id diberikan
    prior_history = []
    if request.session_id:
        saved = store.get_session(request.session_id)
        prior_history = [{"role": m["role"], "content": m["content"]} for m in saved]

    api_messages = []
    if request.system_prompt:
        api_messages.append({"role": "system", "content": request.system_prompt})
    api_messages.extend(prior_history)
    api_messages.extend([{"role": m.role, "content": m.content} for m in request.messages])

    response = await client.chat.completions.create(
        model=request.model,
        messages=api_messages,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )

    reply_text = response.choices[0].message.content or ""
    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else sum(len(m["content"].split()) for m in api_messages)
    output_tokens = usage.completion_tokens if usage else len(reply_text.split())
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # Update metrik aplikasi & Prometheus
    req.app.state.requests_total += 1
    req.app.state.tokens_total += input_tokens + output_tokens
    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="input").inc(input_tokens)
    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="output").inc(output_tokens)

    # Simpan riwayat percakapan ke SQLite jika session_id tersedia
    last_user_msg = request.messages[-1].content
    if request.session_id:
        store.append_messages(
            request.session_id,
            [{"role": "user", "content": last_user_msg}, {"role": "assistant", "content": reply_text}],
            source="chat",
        )

    background_tasks.add_task(
        log_to_db,
        request.session_id or "anonymous",
        last_user_msg,
        reply_text,
        input_tokens + output_tokens,
        latency_ms,
    )

    return ChatResponse(
        response=reply_text,
        session_id=request.session_id,
        model=request.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


async def stream_chat_response(
    client,
    messages: list[dict],
    model: str,
    temperature: float,
    max_tokens: int,
    session_id: Optional[str],
    store,
    app_state,
) -> AsyncGenerator[str, None]:
    """Yield SSE-formatted events: data: {json}\n\n"""
    full_reply: list[str] = []
    input_tokens = sum(len(m["content"].split()) for m in messages)
    output_tokens = 0

    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                input_tokens = chunk.usage.prompt_tokens or input_tokens
                output_tokens = chunk.usage.completion_tokens or output_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                full_reply.append(text)
                event = json.dumps({"type": "token", "content": text})
                yield f"data: {event}\n\n"

        joined_reply = "".join(full_reply)
        if output_tokens == 0:
            output_tokens = max(1, len(joined_reply.split()))

        app_state.requests_total += 1
        app_state.tokens_total += input_tokens + output_tokens
        LLM_TOKENS_TOTAL.labels(model=model, token_type="input").inc(input_tokens)
        LLM_TOKENS_TOTAL.labels(model=model, token_type="output").inc(output_tokens)

        if session_id:
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            store.append_messages(
                session_id,
                [{"role": "user", "content": last_user}, {"role": "assistant", "content": joined_reply}],
                source="chat_stream",
            )

        done_event = json.dumps(
            {
                "type": "done",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        )
        yield f"data: {done_event}\n\n"
    except Exception as e:
        app_state.requests_errored += 1
        error_event = json.dumps({"type": "error", "detail": str(e)})
        yield f"data: {error_event}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> StreamingResponse:
    client = req.app.state.ollama
    store = req.app.state.conversation_store

    api_messages = []
    if request.system_prompt:
        api_messages.append({"role": "system", "content": request.system_prompt})
    if request.session_id:
        saved = store.get_session(request.session_id)
        api_messages.extend([{"role": m["role"], "content": m["content"]} for m in saved])
    api_messages.extend([{"role": m.role, "content": m.content} for m in request.messages])

    return StreamingResponse(
        stream_chat_response(
            client=client,
            messages=api_messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            session_id=request.session_id,
            store=store,
            app_state=req.app.state,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Transfer-Encoding": "chunked",
        },
    )


# ── Exercise 1: /v1/embed endpoint ────────────────────────────────────────────
@router.post("/embed", response_model=EmbedResponse)
async def embed_texts(
    request: EmbedRequest,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> EmbedResponse:
    start = time.perf_counter()
    client = req.app.state.ollama

    resp = await client.embeddings.create(model=request.model, input=request.texts)
    vectors = [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    req.app.state.requests_total += 1
    return EmbedResponse(
        embeddings=vectors,
        model=request.model,
        count=len(vectors),
        latency_ms=latency_ms,
    )


# ── Exercise 2: GET /v1/sessions/{session_id} ─────────────────────────────────
@router.get("/sessions/{session_id}", response_model=SessionHistoryResponse)
async def get_session_history(
    session_id: str,
    req: Request,
    api_key: str = Depends(rate_limit_dep),
) -> SessionHistoryResponse:
    store = req.app.state.conversation_store
    msgs = store.get_session(session_id)
    return SessionHistoryResponse(
        session_id=session_id,
        messages=msgs,
        count=len(msgs),
    )