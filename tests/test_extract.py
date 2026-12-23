"""Unit tests for PDF extraction and text preprocessing."""

from pathlib import Path
import fitz
import pytest

from app.exceptions import ExtractionError
from app.extract import clean_page_text, extract_pdf_pages


def _make_pdf(path: Path, pages_text: list[str]) -> Path:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def test_clean_page_text_fixes_wraps_and_duplicates():
    raw = "Sound is pro-\nduced by vibra-\ntion.\nSound is produced by vibration.\n12\n"
    cleaned = clean_page_text(raw)
    assert "produced" in cleaned
    assert "vibration." in cleaned
    assert "\n12" not in cleaned
    assert cleaned.count("Sound is produced by vibration.") == 1


def test_extract_pdf_pages_preserves_page_numbers(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "sample.pdf", ["Chapter 1\nSound travels in waves.", "Echo is reflected sound."])
    records = extract_pdf_pages(pdf)
    assert len(records) == 2
    assert records[0]["page"] == 1
    assert "Sound travels in waves." in records[0]["text"]
    assert records[1]["page"] == 2
    assert "Echo is reflected sound." in records[1]["text"]


def test_extract_scanned_empty_pdf_raises(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "scanned.pdf", ["", ""])
    with pytest.raises(ExtractionError, match="No extractable text"):
        extract_pdf_pages(pdf)


def test_extract_corrupted_pdf_raises(tmp_path: Path):
    bad = tmp_path / "corrupt.pdf"
    bad.write_bytes(b"not a pdf at all")
    with pytest.raises(ExtractionError):
        extract_pdf_pages(bad)
