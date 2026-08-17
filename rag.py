"""
rag.py

Orchestrates the pipeline: ingest a folder of documents -> chunk ->
embed -> build a searchable index; then, per question, retrieve the
most relevant chunks and generate an answer grounded in them.
"""

from pathlib import Path

from chunking import chunk_document
from embeddings import embed_query, embed_texts
from ingest import load_folder
from llm import DEFAULT_MODEL_PATH, generate_answer
from retrieve import VectorIndex


def build_index(folder: Path, chunk_size: int | None = None, overlap: int | None = None) -> VectorIndex:
    """Ingest every supported document in `folder` and build a VectorIndex over it."""
    documents = load_folder(folder)
    if not documents:
        raise ValueError(f"No supported documents (.txt/.md/.pdf) found in {folder}")

    all_chunks: list[dict] = []
    for source, text in documents:
        kwargs = {}
        if chunk_size is not None:
            kwargs["chunk_size"] = chunk_size
        if overlap is not None:
            kwargs["overlap"] = overlap
        all_chunks.extend(chunk_document(source, text, **kwargs))

    if not all_chunks:
        raise ValueError(f"Documents in {folder} produced no chunks (are they empty?)")

    vectors = embed_texts([c["text"] for c in all_chunks])
    return VectorIndex(vectors, all_chunks)


def answer_question(
    index: VectorIndex,
    question: str,
    top_k: int = 4,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict:
    """
    Retrieve the top_k chunks most relevant to `question` and generate an
    answer grounded in them. Returns {"answer": str, "sources": list[dict]}
    - sources are the retrieved chunks (with their similarity score), so
    the answer can be checked against exactly what the model was given.
    """
    query_vector = embed_query(question)
    retrieved = index.search(query_vector, top_k=top_k)
    answer = generate_answer(question, retrieved, model_path=model_path)
    return {"answer": answer, "sources": retrieved}
