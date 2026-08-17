import numpy as np

import rag


class _FakeIndex:
    """Stands in for VectorIndex so tests can fix search() output directly
    - and, since answer_question() only ever calls .search(), building a
    real embedding index is not needed to exercise the gate/rerank wiring."""

    def __init__(self, results):
        self._results = results
        self.last_top_k = None

    def search(self, query_embedding, top_k=4):
        self.last_top_k = top_k
        return self._results


def _chunk(score, source="a.txt", text="some text"):
    return {"source": source, "chunk_index": 0, "text": text, "score": score}


def _raise(*a, **k):
    raise AssertionError("should not have been called")


def test_answer_question_below_threshold_abstains_without_calling_llm_or_rerank(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda question: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(rag, "generate_answer", _raise)
    monkeypatch.setattr(rag, "rerank", _raise)
    index = _FakeIndex([_chunk(score=rag.NO_ANSWER_THRESHOLD - 0.01)])

    result = rag.answer_question(index, "is this free?")

    assert result["answer"] == rag.NO_ANSWER_MESSAGE


def test_answer_question_at_or_above_threshold_reranks_then_calls_llm(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda question: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(rag, "generate_answer", lambda question, chunks, model_path=None: chunks[0]["text"])

    candidates = [
        _chunk(score=rag.NO_ANSWER_THRESHOLD, source="a.txt", text="a"),
        _chunk(score=0.4, source="b.txt", text="b"),
    ]
    reranked = [candidates[1]]  # rerank promotes b.txt above a.txt
    monkeypatch.setattr(rag, "rerank", lambda question, chunks, top_k: reranked)
    index = _FakeIndex(candidates)

    result = rag.answer_question(index, "what formats are supported?", top_k=1)

    assert result["answer"] == "b"
    assert result["sources"] == reranked
    # Reranking needs a wider candidate pool than the final top_k to promote from.
    assert index.last_top_k == rag.RERANK_CANDIDATES


def test_answer_question_use_rerank_false_skips_reranking(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda question: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(rag, "generate_answer", lambda question, chunks, model_path=None: "a grounded answer")
    monkeypatch.setattr(rag, "rerank", _raise)
    index = _FakeIndex([_chunk(score=rag.NO_ANSWER_THRESHOLD, source="a.txt")])

    result = rag.answer_question(index, "what formats are supported?", top_k=1, use_rerank=False)

    assert result["answer"] == "a grounded answer"
    assert index.last_top_k == 1


def test_answer_question_empty_index_abstains_without_calling_llm_or_rerank(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda question: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(rag, "generate_answer", _raise)
    monkeypatch.setattr(rag, "rerank", _raise)
    index = _FakeIndex([])

    result = rag.answer_question(index, "anything")

    assert result["answer"] == rag.NO_ANSWER_MESSAGE
    assert result["sources"] == []
