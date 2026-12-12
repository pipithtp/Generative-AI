import time
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from src.config import DEFAULT_EMBED_MODEL
from src.middleware.rate_limit import rate_limit_dep
from src.models.requests import RAGRequest
from src.models.responses import RAGResponse
from src.services.store import LLM_TOKENS_TOTAL, log_to_db

router = APIRouter()


@router.post("/rag/index")
async def index_documents(
    req: Request,
    body: dict,
    api_key: str = Depends(rate_limit_dep),
) -> dict:
    """
    Index documents into a named ChromaDB collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])
    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    if not hasattr(req.app.state, "chroma_collections"):
        import chromadb

        req.app.state.chroma_client = chromadb.Client()
        req.app.state.chroma_collections = {}

    if collection_name not in req.app.state.chroma_collections:
        req.app.state.chroma_collections[collection_name] = (
            req.app.state.chroma_client.get_or_create_collection(
                collection_name, metadata={"hnsw:space": "cosine"}
            )
        )

    col = req.app.state.chroma_collections[collection_name]
    client = req.app.state.ollama

    texts = [d["text"] for d in documents]
    metas = [d.get("metadata") or {"source": "api_upload"} for d in documents]

    emb_resp = await client.embeddings.create(model=DEFAULT_EMBED_MODEL, input=texts)
    embeddings = [e.embedding for e in sorted(emb_resp.data, key=lambda x: x.index)]

    col.add(
        ids=[f"{collection_name}_{i}_{abs(hash(t)) % 10**8}" for i, t in enumerate(texts)],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )
    req.app.state.requests_total += 1
    return {"indexed": len(documents), "collection": collection_name, "total": col.count()}


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(
    request: RAGRequest,
    req: Request,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(rate_limit_dep),
) -> RAGResponse:
    start = time.perf_counter()
    client = req.app.state.ollama
    store = req.app.state.conversation_store

    # 1. Embed query menggunakan model embedding lokal Ollama
    emb_resp = await client.embeddings.create(
        model=DEFAULT_EMBED_MODEL,
        input=[request.query],
    )
    q_vector = emb_resp.data[0].embedding

    # 2. Retrieve dari ChromaDB
    collection = getattr(req.app.state, "chroma_collections", {}).get(request.collection_name)
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    if collection.count() == 0:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            session_id=request.session_id,
        )

    query_kwargs: dict = {
        "query_embeddings": [q_vector],
        "n_results": min(request.k, collection.count()),
        "include": ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter

    results = collection.query(**query_kwargs)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            session_id=request.session_id,
        )

    # 3. Build context
    context = "\n\n---\n\n".join(
        f"[Source: {m.get('source', 'unknown')}]\n{chunk}" for chunk, m in zip(chunks, metas)
    )

    # 4. Generate jawaban
    response = await client.chat.completions.create(
        model=request.model,
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": "Answer the question using ONLY the provided context. If the context is insufficient, say so clearly. Do not hallucinate.",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {request.query}",
            },
        ],
    )

    answer_text = response.choices[0].message.content or ""
    usage = response.usage
    in_tok = usage.prompt_tokens if usage else len(context.split()) + len(request.query.split())
    out_tok = usage.completion_tokens if usage else len(answer_text.split())
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    req.app.state.requests_total += 1
    req.app.state.tokens_total += in_tok + out_tok
    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="input").inc(in_tok)
    LLM_TOKENS_TOTAL.labels(model=request.model, token_type="output").inc(out_tok)

    if request.session_id:
        store.append_messages(
            request.session_id,
            [{"role": "user", "content": request.query}, {"role": "assistant", "content": answer_text}],
            source="rag",
        )

    background_tasks.add_task(
        log_to_db,
        request.session_id or "anonymous",
        request.query,
        answer_text,
        in_tok + out_tok,
        latency_ms,
    )

    sources = [
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **meta}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]

    return RAGResponse(
        answer=answer_text,
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=latency_ms,
        session_id=request.session_id,
    )