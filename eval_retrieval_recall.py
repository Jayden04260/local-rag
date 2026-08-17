"""
eval_retrieval_recall.py

Retrieval-ranking eval: for each hand-labelled question, does the correct
source document actually show up near the top of the search results? This
is a different question from eval_retrieval_gate.py, which measures the
answerable/unanswerable abstain decision - a system could get every abstain
decision right while still ranking the correct chunk 3rd instead of 1st,
which this script is what would catch.

At the default chunk settings, each file in eval/sample_docs/ is short
enough to become exactly one chunk, which makes ranking close to trivial
(3 candidates total) and says nothing about the chunk-size/overlap tradeoff
called out in the README's Limitations section. So this sweeps a few
chunk_size/overlap configs, forcing each document into multiple smaller
chunks, and reports recall@k and mean reciprocal rank (MRR) per config -
in the same spirit as this author's other projects' hyperparameter
comparison scripts (e.g. emotisense's model-comparison tables).

Not a pass/fail test - a measurement script. Run it directly:

    python eval_retrieval_recall.py
"""

from pathlib import Path

from embeddings import embed_query
from rag import build_index

DOCS_PATH = Path(__file__).parent / "eval" / "sample_docs"

# (question, expected_source) - hand-labelled against the actual contents
# of eval/sample_docs/, reusing the answerable half of
# eval_retrieval_gate.py's EVAL_SET (that script already established these
# questions are genuinely answerable from this corpus; this one adds which
# specific document the answer lives in).
EVAL_SET = [
    ("What formats does this tool support?", "about-this-tool.txt"),
    ("How does it keep my data private?", "about-this-tool.txt"),
    ("What does it use for retrieval?", "about-this-tool.txt"),
    ("How do I install this tool?", "setup.txt"),
    ("What Python version is required?", "setup.txt"),
    ("Where do I put the downloaded model file?", "setup.txt"),
    ("Does it support scanned PDF files?", "limitations.txt"),
    ("Does it scan subfolders for documents?", "limitations.txt"),
    ("Is inference fast on CPU?", "limitations.txt"),
]

# (chunk_size, overlap) configs to compare. DEFAULT is what the tool
# actually ships with (chunking.DEFAULT_CHUNK_SIZE/DEFAULT_OVERLAP); the
# others are deliberately small enough to split these short documents into
# multiple chunks each, so ranking has more than 3 candidates to work with.
CONFIGS = [
    ("default (800/150)", None, None),
    ("medium (300/50)", 300, 50),
    ("small (150/30)", 150, 30),
]

MAX_K = 4


def _rank_of_first_correct(results: list[dict], expected_source: str) -> int | None:
    """1-based rank of the first result from expected_source, or None if
    it doesn't appear in the returned results at all."""
    for rank, chunk in enumerate(results, start=1):
        if chunk["source"] == expected_source:
            return rank
    return None


def main() -> None:
    print(f"Evaluating {len(EVAL_SET)} questions against {DOCS_PATH}\n")

    for label, chunk_size, overlap in CONFIGS:
        index = build_index(DOCS_PATH, chunk_size=chunk_size, overlap=overlap)
        ranks: list[int | None] = []

        for question, expected_source in EVAL_SET:
            query_vector = embed_query(question)
            results = index.search(query_vector, top_k=MAX_K)
            ranks.append(_rank_of_first_correct(results, expected_source))

        n = len(ranks)
        recall_at = {
            k: sum(1 for r in ranks if r is not None and r <= k) / n for k in (1, 2, 4)
        }
        mrr = sum((1 / r) if r is not None else 0.0 for r in ranks) / n
        misses = sum(1 for r in ranks if r is None)

        print(f"{label}: {len(index)} chunks")
        print(
            f"  recall@1={recall_at[1]:.2f}  recall@2={recall_at[2]:.2f}  "
            f"recall@4={recall_at[4]:.2f}  MRR={mrr:.2f}  "
            f"misses (not in top {MAX_K})={misses}/{n}"
        )
        print()

    print(
        "Note: expect 1.00 across the board here - eval/sample_docs/ is three\n"
        "topically distinct documents, so ranking is close to saturated at any\n"
        "chunk size. The value of this harness isn't this particular result;\n"
        "it's having a recall@k regression check in place before the corpus or\n"
        "question set grows to something where chunk size actually matters."
    )


if __name__ == "__main__":
    main()
