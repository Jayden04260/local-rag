import numpy as np

import rag


class _FakeIndex:
    """Stands in for VectorIndex so tests can fix search() output directly
    - and, since answer_question() only ever calls .search(), building a
    real embedding index is not needed to exercise the gate."""

    def __init__(self, results):
        self._results = results

    def search(self, query_embedding, top_k=4):
        return self._results


def _chunk(score, source="a.txt", text="some text"):
    return {"source": source, "chunk_index": 0, "text": text, "score": score}


def test_answer_question_below_threshold_abstains_without_calling_llm(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda question: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(
        rag, "generate_answer", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM should not be called"))
    )
    index = _FakeIndex([_chunk(score=rag.NO_ANSWER_THRESHOLD - 0.01)])

    result = rag.answer_question(index, "is this free?")

    assert result["answer"] == rag.NO_ANSWER_MESSAGE


def test_answer_question_at_or_above_threshold_calls_llm(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda question: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(rag, "generate_answer", lambda question, chunks, model_path=None: "a grounded answer")
    index = _FakeIndex([_chunk(score=rag.NO_ANSWER_THRESHOLD)])

    result = rag.answer_question(index, "what formats are supported?")

    assert result["answer"] == "a grounded answer"


def test_answer_question_empty_index_abstains_without_calling_llm(monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda question: np.zeros(3, dtype=np.float32))
    monkeypatch.setattr(
        rag, "generate_answer", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM should not be called"))
    )
    index = _FakeIndex([])

    result = rag.answer_question(index, "anything")

    assert result["answer"] == rag.NO_ANSWER_MESSAGE
    assert result["sources"] == []
