import sys
import types

import pytest

from ingest import _ocr_page, load_document, load_folder


def test_load_document_reads_txt(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello world", encoding="utf-8")
    assert load_document(path) == "hello world"


def test_load_document_reads_md(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# heading\ncontent", encoding="utf-8")
    assert load_document(path) == "# heading\ncontent"


def test_load_document_unsupported_extension_raises(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(path)


def test_load_folder_skips_unsupported_files(tmp_path):
    (tmp_path / "a.txt").write_text("text content", encoding="utf-8")
    (tmp_path / "b.docx").write_text("unsupported", encoding="utf-8")

    docs = load_folder(tmp_path)
    assert docs == [("a.txt", "text content")]


def test_load_folder_skips_empty_files(tmp_path):
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    (tmp_path / "real.txt").write_text("real content", encoding="utf-8")

    docs = load_folder(tmp_path)
    assert docs == [("real.txt", "real content")]


def test_load_folder_is_sorted_and_recursive(tmp_path):
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    subdir = tmp_path / "sub"
    subdir.mkdir()
    (subdir / "c.txt").write_text("c", encoding="utf-8")

    docs = load_folder(tmp_path)
    assert docs == [("a.txt", "a"), ("b.txt", "b"), ("sub/c.txt", "c")]


def test_load_folder_skips_hidden_directories(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    hidden = tmp_path / ".git"
    hidden.mkdir()
    (hidden / "config.txt").write_text("should not be indexed", encoding="utf-8")

    docs = load_folder(tmp_path)
    assert docs == [("a.txt", "a")]


def test_load_folder_empty_folder_returns_empty_list(tmp_path):
    assert load_folder(tmp_path) == []


class _FakeImageFile:
    def __init__(self, image):
        self.image = image


class _FakePage:
    def __init__(self, images):
        self.images = images


def test_ocr_page_runs_pytesseract_on_each_embedded_image(monkeypatch):
    fake_pytesseract = types.SimpleNamespace(image_to_string=lambda image: f"text from {image}")
    monkeypatch.setitem(sys.modules, "pytesseract", fake_pytesseract)

    page = _FakePage([_FakeImageFile("img1"), _FakeImageFile("img2")])
    assert _ocr_page(page) == "text from img1\ntext from img2"


def test_ocr_page_skips_images_that_fail_to_ocr(monkeypatch):
    def image_to_string(image):
        if image == "bad":
            raise ValueError("corrupt image")
        return f"text from {image}"

    fake_pytesseract = types.SimpleNamespace(image_to_string=image_to_string)
    monkeypatch.setitem(sys.modules, "pytesseract", fake_pytesseract)

    page = _FakePage([_FakeImageFile("good"), _FakeImageFile("bad")])
    assert _ocr_page(page) == "text from good"


def test_ocr_page_returns_empty_string_when_pytesseract_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    page = _FakePage([_FakeImageFile("img1")])
    assert _ocr_page(page) == ""


def test_load_document_pdf_with_no_text_and_no_images_returns_empty_string(tmp_path):
    from pypdf import PdfWriter

    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as f:
        writer.write(f)

    assert load_document(path) == ""
