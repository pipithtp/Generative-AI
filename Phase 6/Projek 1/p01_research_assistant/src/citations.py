import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import re
from src.retriever import RetrievedChunk

def extract_cited_sources(answer: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """Parse [Source N] markers from the answer and return the referenced chunks."""
    cited_indices: list[int] = []
    for match in re.finditer(r"\[Source\s*(\d+)\]", answer):
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(chunks) and idx not in cited_indices:
            cited_indices.append(idx)
    return [
        {
            "number": idx + 1,
            "source": chunks[idx].source,
            "page": chunks[idx].page,
            "score": chunks[idx].score,
            "excerpt": chunks[idx].text[:200] + ("..." if len(chunks[idx].text) > 200 else ""),
        }
        for idx in cited_indices
    ]

def format_sources_for_display(cited: list[dict]) -> str:
    """Format cited sources as a readable markdown list."""
    if not cited:
        return ""
    lines = ["\n\n**Sources used:**"]
    for c in cited:
        page_info = f", p.{c['page']}" if c.get("page") else ""
        lines.append(f"- **[Source {c['number']}]** {c['source']}{page_info} (relevance: {c['score']:.2f})")
    return "\n".join(lines)


if __name__ == "__main__":
    print("=== Test 5: src/citations.py (Citation Extraction & Formatting) ===")
    dummy_chunks = [
        RetrievedChunk(text="ChromaDB menyimpan vector embeddings secara persisten.", source="contoh_dokumen_riset.md", page=1, chunk_index=0, score=0.89),
        RetrievedChunk(text="Cosine similarity digunakan untuk mencari potongan paling relevan.", source="contoh_dokumen_riset.md", page=1, chunk_index=1, score=0.84),
    ]
    sample_answer = "Vector embeddings disimpan di ChromaDB [Source 1], lalu dicari menggunakan cosine similarity [Source 2]."
    cited = extract_cited_sources(sample_answer, dummy_chunks)
    print("Extracted Metadata:", cited)
    print(format_sources_for_display(cited))
