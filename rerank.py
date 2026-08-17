"""
rerank.py

Cross-encoder re-ranking of retrieved chunks before generation. Cosine
similarity search (retrieve.py) embeds the query and each chunk
independently and compares the two vectors - fast enough to search a
whole corpus, but it can't see how a specific query word interacts with
a specific chunk word. A cross-encoder scores a (query, chunk) pair
jointly through one transformer pass, which is far too slow to run
against every chunk in a large corpus but is exactly the right shape of
tool for re-scoring a small candidate set the cosine search already
narrowed down - measured at well under a second for 8 candidates on CPU
(see rag.RERANK_CANDIDATES), so it doesn't meaningfully add to per-
question latency once the model is loaded.
"""

DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None
_model_name = None


def _get_model(model_name: str = DEFAULT_MODEL_NAME):
    global _model, _model_name
    if _model is None or _model_name != model_name:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(model_name)
        _model_name = model_name
    return _model


def rerank(query: str, chunks: list[dict], top_k: int, model_name: str = DEFAULT_MODEL_NAME) -> list[dict]:
    """
    Re-score `chunks` against `query` with a cross-encoder and return the
    top_k, highest cross-encoder score first, each as
    {**chunk, "rerank_score": float}. The original cosine "score" field
    from retrieve.VectorIndex.search is left untouched on each chunk -
    rag.py's no-answer gate is calibrated against that cosine score, not
    this one, and reranking only reorders/narrows an already-retrieved
    candidate set rather than replacing the retrieval step.
    """
    if not chunks:
        return []

    model = _get_model(model_name)
    pairs = [(query, c["text"]) for c in chunks]
    scores = model.predict(pairs)

    scored = [{**c, "rerank_score": float(s)} for c, s in zip(chunks, scores)]
    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    return scored[:top_k]
