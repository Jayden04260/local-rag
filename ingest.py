"""
ingest.py

Loads documents from a folder into plain text, ready for chunking.
Supports .txt/.md (read directly) and .pdf (via pypdf, with an optional
OCR fallback for scanned pages - see _ocr_page). Anything else in the
folder is skipped rather than raising, so a stray non-document file
doesn't take the whole ingestion run down.
"""

from pathlib import Path

_TEXT_EXTENSIONS = {".txt", ".md"}


def _ocr_page(page) -> str:
    """
    OCR fallback for a PDF page with no extractable text - typically a
    scanned/image-only page, where the page is really just one big
    embedded image rather than encoded text. Runs Tesseract (via
    pytesseract) over each image embedded in the page and joins the
    results.

    pytesseract/Pillow are an optional extra (requirements-ocr.txt), not
    a base dependency - see README "Optional: OCR for scanned PDFs" for
    why. If they aren't installed, or the Tesseract binary itself isn't
    on PATH, this returns "" instead of raising, so a scanned PDF
    degrades to the same "no usable text" behavior as before rather than
    crashing the whole ingest run over one page.
    """
    try:
        import pytesseract
    except ImportError:
        return ""

    texts = []
    for image_file in page.images:
        try:
            texts.append(pytesseract.image_to_string(image_file.image))
        except Exception:
            continue
    return "\n".join(t for t in texts if t.strip())


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if not text.strip():
            text = _ocr_page(page)
        pages.append(text)
    return "\n".join(pages)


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
