from openai import OpenAI

# Import dari file-file Modul 15 yang sudah ada di foldermu
from m15_2_chunking import Chunk, fixed_char_chunk
from m15_2_recursive_split import recursive_split
from m15_2_sentence_chunking import sentence_chunk
from m15_3_embedding_indexing import RAGIndexer
from m15_4_retrieval_pipeline import RAGRetriever
from m15_5_context_injection import RAGPromptBuilder
from m15_6_reranking import retrieve_and_rerank

ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """

    def __init__(
        self,
        indexer: RAGIndexer,
        retriever: RAGRetriever,
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)

        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "llama3.2:3b",
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
                model=model,
            )
        else:
            chunks = self.retriever.retrieve(
                question,
                k=self.final_k,
                metadata_filter=metadata_filter,
            )

        system, user = self.prompt_builder.build(question, chunks)

        response = ollama_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    indexer = RAGIndexer(
        collection_name="full_rag_demo",
        persist_dir="./Phase 4/Modul 15/rag_index",
    )
    retriever = RAGRetriever(indexer._collection)
    rag = RAGPipeline(indexer=indexer, retriever=retriever, use_reranking=False, final_k=2)

    docs = [
        """Retrieval-Augmented Generation (RAG) memiliki tiga tahap utama: Indexing, Retrieval, dan Generation.
        Pada tahap Indexing, dokumen mentah dipecah menjadi chunks, diubah menjadi vektor embedding, lalu disimpan ke vector database seperti ChromaDB.""",
        """Masalah paling umum pada RAG meliputi Retrieval failure (dokumen yang tepat tidak ditemukan karena ukuran chunk salah),
        Context too long, Hallucination (LLM mengabaikan konteks), dan Stale index (database belum diperbarui dengan dokumen baru).""",
    ]
    doc_ids = ["rag_architecture", "rag_failure_modes"]

    rag.add_documents(docs, doc_ids, strategy="recursive", chunk_size=200, overlap=30)
    result = rag.query("Apa saja masalah paling umum pada sistem RAG?", model="llama3.2:3b")
    print("Answer:\n", result["answer"])