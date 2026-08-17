from rerank import rerank


def _chunk(source, text, score=0.0):
    return {"source": source, "chunk_index": 0, "text": text, "score": score}


def test_rerank_promotes_the_most_relevant_chunk_to_top():
    query = "How much does standard shipping cost?"
    chunks = [
        _chunk("warranty.txt", "All products include a 1-year limited warranty covering manufacturing defects."),
        _chunk("shipping.txt", "Standard shipping is free on orders over $50 and costs $6.99 otherwise."),
        _chunk("refund.txt", "Refunds are available within 30 days of purchase in original packaging."),
    ]

    results = rerank(query, chunks, top_k=2)

    assert len(results) == 2
    assert results[0]["source"] == "shipping.txt"
    assert "rerank_score" in results[0]
    assert results[0]["rerank_score"] >= results[1]["rerank_score"]


def test_rerank_preserves_original_cosine_score_field():
    chunks = [_chunk("a.txt", "some relevant text", score=0.42)]
    results = rerank("a query", chunks, top_k=1)
    assert results[0]["score"] == 0.42


def test_rerank_empty_chunks_returns_empty_list():
    assert rerank("anything", [], top_k=4) == []


def test_rerank_top_k_larger_than_chunks_returns_all():
    chunks = [_chunk("a.txt", "only one chunk")]
    results = rerank("a query", chunks, top_k=10)
    assert len(results) == 1
