"""
eval_retrieval_recall.py

Retrieval-ranking eval: for each hand-labelled question, does the correct
source document actually show up near the top of the search results? This
is a different question from eval_retrieval_gate.py, which measures the
answerable/unanswerable abstain decision - a system could get every abstain
decision right while still ranking the correct chunk 3rd instead of 1st,
which this script is what would catch.

Uses its own corpus, eval/recall_docs/ - a small set of support-policy
documents (refunds, shipping, warranty, billing) written to deliberately
overlap in vocabulary: shipping-policy.txt talks about refunds too,
warranty-policy.txt explicitly contrasts itself with a refund, and "store
credit" shows up in both refund-policy.txt and account-billing.txt. That
overlap is the point - eval/gate_docs/ (used by eval_retrieval_gate.py) is
three topically distinct documents about the tool itself, which made an
earlier version of this script trivially saturate at recall@1=1.00
regardless of chunk size. Real documents aren't that tidy, and a
retrieval eval that can't fail isn't measuring anything.

Sweeps a few chunk_size/overlap configs and reports recall@k and mean
reciprocal rank (MRR) per config - a real answer to the chunk-size/overlap
tradeoff called out in the README's Limitations section, in the same
spirit as this author's other projects' hyperparameter comparison scripts
(e.g. emotisense's model-comparison tables). For each config it also
reports the same metrics after cross-encoder re-ranking (rerank.py), so
the "does re-ranking actually help" claim in the README has a number
behind it too, not just a latency benchmark.

Not a pass/fail test - a measurement script. Run it directly:

    python eval_retrieval_recall.py
"""

from pathlib import Path

from embeddings import embed_query
from rag import RERANK_CANDIDATES, build_index
from rerank import rerank

DOCS_PATH = Path(__file__).parent / "eval" / "recall_docs"

# (question, expected_source) - hand-labelled against the actual contents
# of eval/recall_docs/. Several questions are deliberately adjacent to a
# distractor document that shares vocabulary with the correct one (e.g.
# question 6 mentions "refund" but the answer lives in shipping-policy.txt,
# not refund-policy.txt) - that's what makes ranking non-trivial.
EVAL_SET = [
    ("How many days do I have to return an unused item for a refund?", "refund-policy.txt"),
    ("What happens if my order arrives damaged?", "refund-policy.txt"),
    ("Is store credit an option instead of a cash refund?", "refund-policy.txt"),
    ("How much does standard shipping cost?", "shipping-policy.txt"),
    ("Who pays customs duties on international orders?", "shipping-policy.txt"),
    ("Can I get a refund for a shipping delay caused by bad weather?", "shipping-policy.txt"),
    ("What does the product warranty cover?", "warranty-policy.txt"),
    ("Can I extend my warranty after I've already bought the product?", "warranty-policy.txt"),
    ("What's the difference between a warranty claim and a refund?", "warranty-policy.txt"),
    ("How do I report an unrecognized charge on my account?", "account-billing.txt"),
    ("When does a subscription renewal charge go through if I cancel late?", "account-billing.txt"),
    ("Can I withdraw my store credit balance as cash?", "account-billing.txt"),
]

# (chunk_size, overlap) configs to compare. DEFAULT is what the tool
# actually ships with (chunking.DEFAULT_CHUNK_SIZE/DEFAULT_OVERLAP); the
# others are deliberately smaller, splitting these ~800-1000 char documents
# into multiple focused chunks instead of one chunk per document.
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


def _report(label: str, ranks: list[int | None]) -> None:
    n = len(ranks)
    recall_at = {k: sum(1 for r in ranks if r is not None and r <= k) / n for k in (1, 2, 4)}
    mrr = sum((1 / r) if r is not None else 0.0 for r in ranks) / n
    misses = sum(1 for r in ranks if r is None)
    print(
        f"  {label}: recall@1={recall_at[1]:.2f}  recall@2={recall_at[2]:.2f}  "
        f"recall@4={recall_at[4]:.2f}  MRR={mrr:.2f}  misses (not in top {MAX_K})={misses}/{n}"
    )


def main() -> None:
    print(f"Evaluating {len(EVAL_SET)} questions against {DOCS_PATH}\n")

    for label, chunk_size, overlap in CONFIGS:
        index = build_index(DOCS_PATH, chunk_size=chunk_size, overlap=overlap)
        cosine_ranks: list[int | None] = []
        reranked_ranks: list[int | None] = []

        for question, expected_source in EVAL_SET:
            query_vector = embed_query(question)
            candidates = index.search(query_vector, top_k=max(RERANK_CANDIDATES, MAX_K))
            cosine_ranks.append(_rank_of_first_correct(candidates[:MAX_K], expected_source))

            reranked = rerank(question, candidates, top_k=MAX_K)
            reranked_ranks.append(_rank_of_first_correct(reranked, expected_source))

        print(f"{label}: {len(index)} chunks")
        _report("cosine only  ", cosine_ranks)
        _report("+ re-ranking ", reranked_ranks)
        print()


if __name__ == "__main__":
    main()
