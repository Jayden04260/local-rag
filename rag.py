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
from rerank import rerank
from retrieve import VectorIndex

# How many chunks the initial cosine search retrieves before re-ranking
# narrows that down to top_k. Wider than top_k on purpose - re-ranking can
# only promote a chunk that cosine search already pulled into this
# candidate set, so it needs more raw material than the final answer uses.
RERANK_CANDIDATES = 8

# Below this top-retrieved-chunk cosine score, skip generation entirely and
# abstain instead. Chosen by eval_retrieval_gate.py's threshold sweep against
# a hand-labelled answerable/unanswerable question set (see that file for the
# full writeup): 0.25 gave the best split (13/15) of any single cutoff. The
# two misses at that threshold are explainable, not noise - a paraphrased
# answerable question scoring just under it, and one topically-adjacent
# decoy question ("cost to run" vs. "free to use") scoring just over it that
# no single cosine cutoff can separate from a true positive. Below 0.25 the
# model was observed to hallucinate a confident wrong answer rather than
# admit the corpus doesn't cover the question.
NO_ANSWER_THRESHOLD = 0.25
NO_ANSWER_MESSAGE = "I don't know - the indexed documents don't appear to cover this."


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
    use_rerank: bool = True,
) -> dict:
    """
    Retrieve the chunks most relevant to `question` and generate an answer
    grounded in them. Returns {"answer": str, "sources": list[dict]} -
    sources are the chunks actually handed to the model (with their
    similarity score), so the answer can be checked against exactly what
    it was given.

    If the top retrieved score is below NO_ANSWER_THRESHOLD, generation is
    skipped and the answer is a fixed "I don't know" message instead -
    see NO_ANSWER_THRESHOLD's docstring for why this gate exists. This
    check runs against the initial cosine search result, before
    re-ranking, since that's what NO_ANSWER_THRESHOLD was calibrated
    against.

    When use_rerank is True (the default), RERANK_CANDIDATES chunks are
    retrieved by cosine search and then narrowed to top_k by a cross-
    encoder pass (rerank.rerank) - more accurate than cosine search alone
    at picking the single most relevant chunk out of a candidate set, at
    the cost of one extra small-model pass per question. Set False to
    skip that pass and use the raw cosine ranking (e.g. on constrained
    hardware, or to reproduce pre-rerank behavior).
    """
    query_vector = embed_query(question)
    candidate_k = max(top_k, RERANK_CANDIDATES) if use_rerank else top_k
    candidates = index.search(query_vector, top_k=candidate_k)

    if not candidates or candidates[0]["score"] < NO_ANSWER_THRESHOLD:
        return {"answer": NO_ANSWER_MESSAGE, "sources": candidates}

    retrieved = rerank(question, candidates, top_k=top_k) if use_rerank else candidates[:top_k]

    answer = generate_answer(question, retrieved, model_path=model_path)
    return {"answer": answer, "sources": retrieved}
