"""
run.py

One-command "chat with your documents": builds a retrieval index over a
folder of .txt/.md/.pdf files, then answers questions about them in an
interactive loop. Fully local - embeddings and generation both run
in-process, nothing leaves your machine.

Usage:
    python run.py --docs path/to/folder
"""

import argparse
from pathlib import Path

from llm import DEFAULT_MODEL_PATH, ModelNotFoundError
from rag import answer_question, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a folder of local documents.")
    parser.add_argument(
        "--docs", default="docs", help="Folder of .txt/.md/.pdf files to index (default: %(default)s)"
    )
    parser.add_argument(
        "--top-k", type=int, default=4, help="Number of chunks to retrieve per question (default: %(default)s)"
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to a local GGUF model file (default: %(default)s - see README 'Setup')",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Skip cross-encoder re-ranking and use raw cosine-similarity order (faster first run, "
        "since it skips downloading the re-ranker model; see README 'Design choices worth knowing')",
    )
    args = parser.parse_args()

    docs_path = Path(args.docs)
    docs_path.mkdir(parents=True, exist_ok=True)

    print(f"Indexing documents in {args.docs} ...")
    try:
        index = build_index(docs_path)
    except ValueError as exc:
        print(f"\n{exc}\nDrop some .txt/.md/.pdf files in {docs_path.resolve()} and run again.")
        return
    print(f"Indexed {len(index)} chunks. Ask a question, or type 'quit' to exit.\n")

    while True:
        question = input("> ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        try:
            result = answer_question(
                index, question, top_k=args.top_k, model_path=Path(args.model), use_rerank=not args.no_rerank
            )
        except ModelNotFoundError as exc:
            print(f"\n{exc}\n")
            continue

        print(f"\n{result['answer']}\n")
        print("Sources:")
        for source in result["sources"]:
            print(f"  [{source['chunk_index']}] {source['source']} (score: {source['score']:.2f})")
        print()


if __name__ == "__main__":
    main()
