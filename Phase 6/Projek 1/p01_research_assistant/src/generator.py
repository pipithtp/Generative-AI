import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
from typing import Generator
from dotenv import load_dotenv
from openai import OpenAI
from src.retriever import RetrievedChunk

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

SYSTEM_PROMPT = """You are a research assistant. Answer the user's question using ONLY
the provided source excerpts. Every factual claim must be followed by a citation in the
format [Source N] corresponding to the numbered sources below.
Rules:
- Only use information from the provided sources.
- If the sources don't contain the answer, say: "I don't have enough information to answer that from the provided documents."
- Never fabricate citations or facts.
- Be thorough but concise."""

def build_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}] {chunk.source}"
        if chunk.page:
            header += f", page {chunk.page}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)

def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
    model: str = "qwen2.5:3b",
    max_tokens: int = 1536,
    temperature: float = 0.3,
) -> Generator[str, None, None]:
    """Stream the LLM answer token by token via local Ollama."""
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", "ollama"))
    context = build_context(chunks)
    user_content = f"Sources:\n{context}\n\n---\n\nQuestion: {question}"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_content})

    stream = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


if __name__ == "__main__":
    print("=== Test 4: src/generator.py (RAG Prompt & Streaming with Citations) ===")
    sample_chunks = [
        RetrievedChunk(
            text="Tahapan pertama RAG adalah Document Ingestion: memecah PDF/teks menjadi chunks 500-800 karakter dengan overlap 100 karakter.",
            source="contoh_dokumen_riset.md",
            page=1,
            chunk_index=0,
            score=0.91,
        )
    ]
    print("Streaming jawaban dari Ollama:")
    for token in stream_answer("Berapa ukuran chunk pada tahap Document Ingestion?", sample_chunks, history=[]):
        print(token, end="", flush=True)
    print()
