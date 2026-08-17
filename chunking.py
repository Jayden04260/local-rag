"""
chunking.py

Splits document text into overlapping, sentence-aware chunks for
embedding and retrieval. Hand-rolled rather than pulling in a text-
splitting library - the logic is simple enough to unit test directly and
keeps the retrieval pipeline free of an extra dependency.

Sentence-aware (splits on sentence boundaries, not raw character counts)
so a chunk boundary doesn't land mid-sentence and hand the LLM a
fragment with no clear meaning.
"""

import re

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

DEFAULT_CHUNK_SIZE = 800  # characters
DEFAULT_OVERLAP = 150  # characters of overlap between consecutive chunks


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on whitespace following ./!/?."""
    text = text.strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """
    Group sentences into chunks of roughly `chunk_size` characters each,
    with the last `overlap` characters of each chunk repeated at the
    start of the next one - so a fact split across two sentences near a
    boundary is still fully present in at least one chunk.

    A single sentence longer than `chunk_size` becomes its own chunk
    rather than being cut mid-sentence.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        if current and current_len + 1 + sentence_len > chunk_size:
            chunks.append(" ".join(current))
            # Carry trailing sentences worth ~`overlap` characters into
            # the next chunk, so context isn't lost at the boundary.
            carry: list[str] = []
            carry_len = 0
            for s in reversed(current):
                if carry_len >= overlap:
                    break
                carry.insert(0, s)
                carry_len += len(s) + 1
            current = carry
            current_len = sum(len(s) + 1 for s in current)

        current.append(sentence)
        current_len += sentence_len + 1

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_document(
    source: str,
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict]:
    """
    Chunk one document's text and attach source metadata to each chunk,
    ready to hand to the embedding step. Returns a list of
    {"source": str, "chunk_index": int, "text": str} dicts.
    """
    return [
        {"source": source, "chunk_index": i, "text": chunk}
        for i, chunk in enumerate(chunk_text(text, chunk_size, overlap))
    ]
