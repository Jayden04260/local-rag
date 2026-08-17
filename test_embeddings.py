import numpy as np

from embeddings import embed_query, embed_texts


def test_embed_texts_returns_l2_normalized_vectors():
    vectors = embed_texts(["a cat sat on the mat", "the weather is nice today"])
    assert vectors.shape[0] == 2
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_embed_texts_empty_input_returns_empty_array():
    vectors = embed_texts([])
    assert vectors.shape[0] == 0


def test_similar_texts_score_higher_than_unrelated_ones():
    vectors = embed_texts(["a dog is a loyal pet", "dogs are loyal animals", "quantum physics is complex"])
    dog_similarity = float(vectors[0] @ vectors[1])
    unrelated_similarity = float(vectors[0] @ vectors[2])
    assert dog_similarity > unrelated_similarity


def test_embed_query_returns_1d_vector():
    vector = embed_query("what is the refund policy?")
    assert vector.ndim == 1
