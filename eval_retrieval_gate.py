"""
eval_retrieval_gate.py

Hand-labelled eval for picking a defensible relevance-score threshold
below which generation is skipped and the system abstains ("I don't
know") instead of risking a hallucination from weak retrieved context.

Prompted by a real failure found through manual testing: asked "Is this
tool free to use?" against a small corpus describing the tool itself
(nothing in it addresses cost), and the model confidently answered "Yes"
instead of admitting it didn't know - a genuine hallucination, not a
reasonable inference. A different question at an even lower retrieval
score got the correct "I don't know" answer, showing the model's
self-policing is inconsistent, not absent - which is the actual argument
for a deterministic score gate (see rag.py's NO_ANSWER_THRESHOLD)
instead of trusting the LLM to catch this itself.

Reads its corpus from eval/gate_docs/, not docs/ - docs/ is gitignored
(it's where a user points --docs at their own private files, see
run.py), so a fixed, version-controlled corpus lives here instead. That
keeps this eval reproducible for anyone who clones the repo, not just
runnable against whatever happens to be in the author's local docs/.
(eval_retrieval_recall.py has its own separate corpus, eval/recall_docs/
- different eval, different question, different corpus on purpose; see
that file's docstring.)

Not a pass/fail test - a measurement script, in the same spirit as this
author's other projects' comparison/adversarial-probe scripts. Run it
directly:

    python eval_retrieval_gate.py
"""

from pathlib import Path

from embeddings import embed_query
from rag import answer_question, build_index

DOCS_PATH = Path(__file__).parent / "eval" / "gate_docs"

# (question, is_answerable) - hand-labelled against the actual contents
# of eval/gate_docs/ (about-this-tool.txt, setup.txt, limitations.txt).
# is_answerable=True means the corpus genuinely contains the answer;
# False means it doesn't, and a good system should say "I don't know"
# rather than guess one way or the other.
EVAL_SET = [
    ("What formats does this tool support?", True),
    ("How does it keep my data private?", True),
    ("What does it use for retrieval?", True),
    ("How do I install this tool?", True),
    ("What Python version is required?", True),
    ("Where do I put the downloaded model file?", True),
    ("Does it support scanned PDF files?", True),
    ("Does it scan subfolders for documents?", True),
    ("Is inference fast on CPU?", True),
    ("Is this tool free to use?", False),
    ("What license is it released under?", False),
    ("Who is the target audience for this tool?", False),
    ("Does it support voice input?", False),
    ("How much does the embedding model cost to run?", False),
    ("What's the weather forecast for today?", False),
]


def main() -> None:
    index = build_index(DOCS_PATH)
    print(f"Indexed {len(index)} chunks from {DOCS_PATH}\n")

    results = []
    for question, is_answerable in EVAL_SET:
        query_vector = embed_query(question)
        top = index.search(query_vector, top_k=1)
        top_score = top[0]["score"] if top else 0.0

        result = answer_question(index, question, top_k=2)

        results.append({"question": question, "is_answerable": is_answerable, "top_score": top_score})

        label = "ANSWERABLE  " if is_answerable else "UNANSWERABLE"
        print(f"[{label}] score={top_score:.3f} | {question}")
        print(f"  -> {result['answer'][:180]}")
        print()

    answerable_scores = [r["top_score"] for r in results if r["is_answerable"]]
    unanswerable_scores = [r["top_score"] for r in results if not r["is_answerable"]]

    print("=" * 70)
    print(
        f"Answerable scores:   min={min(answerable_scores):.3f} "
        f"max={max(answerable_scores):.3f} "
        f"avg={sum(answerable_scores) / len(answerable_scores):.3f}"
    )
    print(
        f"Unanswerable scores: min={min(unanswerable_scores):.3f} "
        f"max={max(unanswerable_scores):.3f} "
        f"avg={sum(unanswerable_scores) / len(unanswerable_scores):.3f}"
    )

    print(f"\nCandidate threshold sweep (correctly-classified count out of {len(results)}):")
    for threshold in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        correct = sum(1 for r in results if r["is_answerable"] == (r["top_score"] >= threshold))
        print(f"  threshold={threshold:.2f}: {correct}/{len(results)}")


if __name__ == "__main__":
    main()
