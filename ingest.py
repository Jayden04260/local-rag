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
    Load every supported document in `folder`, including subfolders.
    Returns a list of (relative_path, text) pairs - relative_path uses
    forward slashes even on Windows, so source citations are stable
    across platforms. Directories whose name starts with "." are skipped
    entirely (not just their contents) so pointing this at a folder that
    happens to contain a .git/.venv/etc doesn't walk into it. Files with
    unsupported extensions, and files that fail to load, are skipped
    with a printed warning rather than aborting the whole run.
    """
    folder = Path(folder)
    supported = _TEXT_EXTENSIONS | {".pdf"}
    documents = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        try:
            text = load_document(path)
        except Exception as exc:
            print(f"Skipping {relative}: {exc}")
            continue
        if text.strip():
            documents.append((relative.as_posix(), text))
    return documents
