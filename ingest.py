"""
ingest.py

Loads documents from a folder into plain text, ready for chunking.
Supports .txt/.md (read directly) and .pdf (via pypdf). Anything else in
the folder is skipped rather than raising, so a stray non-document file
doesn't take the whole ingestion run down.
"""

from pathlib import Path

_TEXT_EXTENSIONS = {".txt", ".md"}


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_document(path: Path) -> str:
    """Load a single file's text content. Raises ValueError for an unsupported extension."""
    suffix = path.suffix.lower()
    if suffix in _TEXT_EXTENSIONS:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        return _load_pdf(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def load_folder(folder: Path) -> list[tuple[str, str]]:
    """
    Load every supported document in `folder` (non-recursive).
    Returns a list of (relative_filename, text) pairs, skipping files
    with unsupported extensions and files that fail to load (printing a
    warning) rather than aborting the whole run.
    """
    folder = Path(folder)
    supported = _TEXT_EXTENSIONS | {".pdf"}
    documents = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        try:
            text = load_document(path)
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
            continue
        if text.strip():
            documents.append((path.name, text))
    return documents
