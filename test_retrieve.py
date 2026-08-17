import numpy as np
import pytest

from retrieve import VectorIndex


def _make_chunk(source, idx, text):
    return {"source": source, "chunk_index": idx, "text": text}


def test_search_returns_top_k_ordered_by_similarity():
    # Three orthonormal-ish vectors in 3D so similarity is unambiguous.
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.9, 0.1, 0.0] / np.linalg.norm([0.9, 0.1, 0.0]),
        ],
        dtype=np.float32,
    )
    chunks = [
        _make_chunk("a.txt", 0, "about cats"),
        _make_chunk("b.txt", 0, "about dogs"),
        _make_chunk("c.txt", 0, "mostly about cats, a little about dogs"),
    ]
    index = VectorIndex(embeddings, chunks)

    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    results = index.search(query, top_k=2)

    assert len(results) == 2
    assert results[0]["source"] == "a.txt"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["source"] == "c.txt"
    assert results[0]["score"] >= results[1]["score"]


def test_search_top_k_larger_than_index_returns_everything():
    embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
    chunks = [_make_chunk("a.txt", 0, "only chunk")]
    index = VectorIndex(embeddings, chunks)

    results = index.search(np.array([1.0, 0.0], dtype=np.float32), top_k=10)
    assert len(results) == 1


def test_search_on_empty_index_returns_empty_list():
    index = VectorIndex(np.zeros((0, 3), dtype=np.float32), [])
    results = index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=4)
    assert results == []


def test_len_matches_chunk_count():
    embeddings = np.zeros((3, 2), dtype=np.float32)
    chunks = [_make_chunk("a.txt", i, "x") for i in range(3)]
    index = VectorIndex(embeddings, chunks)
    assert len(index) == 3


def test_mismatched_embeddings_and_chunks_raises():
    embeddings = np.zeros((2, 3), dtype=np.float32)
    chunks = [_make_chunk("a.txt", 0, "x")]
    with pytest.raises(ValueError):
        VectorIndex(embeddings, chunks)
