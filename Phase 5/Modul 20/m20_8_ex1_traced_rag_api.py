import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import json, logging, time, uuid
from contextlib import asynccontextmanager
import chromadb
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from pydantic import BaseModel
from m20_3_request_tracing import Tracer

tracer = Tracer()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ollama = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    app.state.chroma = chromadb.Client()
    col = app.state.chroma.get_or_create_collection("ex1_docs")
    docs = [
        "Modul 20 membahas observability: Logs, Traces, dan Metrics.",
        "RAGAS dan LLM-as-judge mengevaluasi faithfulness, relevance, dan hallucination.",
        "Reranking mengurutkan ulang dokumen berdasarkan relevansi tertinggi.",
    ]
    emb = await app.state.ollama.embeddings.create(model="nomic-embed-text:latest", input=docs)
    col.add(ids=["d1", "d2", "d3"], documents=docs, embeddings=[e.embedding for e in emb.data])
    app.state.collection = col
    yield
    await app.state.ollama.close()

app = FastAPI(title="20.8 Ex 1 - Traced RAG Endpoint", lifespan=lifespan)

class QueryReq(BaseModel):
    query: str
    k: int = 3

@app.post("/v1/rag/traced")
async def traced_rag(body: QueryReq, req: Request):
    tid = str(uuid.uuid4())[:8]
    client = req.app.state.ollama
    col = req.app.state.collection

    with tracer.span("rag_pipeline", trace_id=tid, query=body.query) as root:
        # 1. Embedding span
        with tracer.span("embedding", trace_id=tid, parent_id=root.span_id) as sp_emb:
            emb_res = await client.embeddings.create(model="nomic-embed-text:latest", input=[body.query])
            q_vec = emb_res.data[0].embedding
            sp_emb.set("dims", len(q_vec))

        # 2. Retrieval span
        with tracer.span("retrieval", trace_id=tid, parent_id=root.span_id) as sp_ret:
            res = col.query(query_embeddings=[q_vec], n_results=body.k)
            docs = res["documents"][0]
            sp_ret.set("docs_found", len(docs))

        # 3. Reranking span (keyword overlap scoring)
        with tracer.span("reranking", trace_id=tid, parent_id=root.span_id) as sp_rerank:
            q_terms = set(body.query.lower().split())
            reranked = sorted(docs, key=lambda d: len(q_terms & set(d.lower().split())), reverse=True)
            top_docs = reranked[:2]
            sp_rerank.set("kept", len(top_docs))

        # 4. Generation span
        with tracer.span("generation", trace_id=tid, parent_id=root.span_id) as sp_gen:
            ctx = "\n".join(top_docs)
            chat_res = await client.chat.completions.create(
                model="qwen2.5:3b",
                messages=[{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {body.query}"}],
            )
            answer = chat_res.choices[0].message.content or ""
            sp_gen.set("output_chars", len(answer))

    spans_json = [s.to_dict() for s in tracer.get_trace(tid)]
    return {"trace_id": tid, "answer": answer, "spans": spans_json}

if __name__ == "__main__":
    print("=== 20.8 Exercise 1: Traced FastAPI RAG Endpoint ===")
    with TestClient(app) as client:
        r = client.post("/v1/rag/traced", json={"query": "Apa saja pilar observability di Modul 20?"})
        print(json.dumps(r.json(), indent=2))
