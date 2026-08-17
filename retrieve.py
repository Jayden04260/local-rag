"""
retrieve.py

Hand-rolled top-k cosine-similarity search over embedded chunks, instead
of pulling in a vector-database dependency (FAISS/Chroma/etc). At the
scale this tool is meant for - a folder of personal documents, not a
web-scale corpus - a plain numpy matrix multiply is fast enough, has no
server to run, and is simple enough to unit test directly.
"""

import numpy as np


class VectorIndex:
    """
    Holds one embedding vector per chunk plus that chunk's metadata
    (source file, chunk index, text). Embeddings are expected to already
    be L2-normalized (embeddings.embed_texts does this) so cosine
    similarity reduces to a plain dot product.
    """

    def __init__(self, embeddings: np.ndarray, chunks: list[dict]):
        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"embeddings has {embeddings.shape[0]} rows but {len(chunks)} chunks were given"
            )
        self.embeddings = embeddings
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[dict]:
        """
        Return the top_k chunks most similar to query_embedding, each as
        {**chunk, "score": float}, highest score first. query_embedding
        must be L2-normalized, same as the index's own embeddings.
        """
        if len(self) == 0:
            return []

        scores = self.embeddings @ query_embedding
        top_k = min(top_k, len(scores))
        # argpartition is O(n) vs a full O(n log n) sort - only the top_k
        # need to end up in order, not the whole score array.
        top_indices = np.argpartition(-scores, top_k - 1)[:top_k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]

        return [{**self.chunks[i], "score": float(scores[i])} for i in top_indices]
