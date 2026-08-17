from chunking import chunk_document, chunk_text, split_sentences


def test_split_sentences_basic():
    text = "First sentence. Second sentence! Third one?"
    assert split_sentences(text) == ["First sentence.", "Second sentence!", "Third one?"]


def test_split_sentences_empty_text():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_chunk_text_single_short_chunk():
    text = "One sentence. Another sentence."
    chunks = chunk_text(text, chunk_size=1000, overlap=100)
    assert chunks == ["One sentence. Another sentence."]


def test_chunk_text_splits_when_over_size():
    sentences = " ".join(f"Sentence number {i}." for i in range(20))
    chunks = chunk_text(sentences, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    for c in chunks:
        # Allow some slack since a chunk always contains whole sentences,
        # but no chunk should run away to many multiples of chunk_size.
        assert len(c) < 300


def test_chunk_text_overlap_repeats_trailing_content():
    sentences = " ".join(f"This is sentence {i} of the document." for i in range(10))
    chunks = chunk_text(sentences, chunk_size=150, overlap=50)
    assert len(chunks) >= 2
    # The end of chunk N should share at least one sentence with the
    # start of chunk N+1.
    first_chunk_sentences = set(split_sentences(chunks[0]))
    second_chunk_sentences = set(split_sentences(chunks[1]))
    assert first_chunk_sentences & second_chunk_sentences


def test_chunk_text_long_single_sentence_becomes_its_own_chunk():
    long_sentence = "word " * 100 + "."
    chunks = chunk_text(long_sentence, chunk_size=50, overlap=10)
    assert len(chunks) == 1


def test_chunk_document_attaches_metadata():
    result = chunk_document("notes.txt", "First sentence. Second sentence.", chunk_size=1000)
    assert result == [{"source": "notes.txt", "chunk_index": 0, "text": "First sentence. Second sentence."}]


def test_chunk_document_empty_text_returns_empty_list():
    assert chunk_document("empty.txt", "") == []
