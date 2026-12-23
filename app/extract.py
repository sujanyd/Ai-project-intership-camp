"""PDF text extraction and preprocessing using PyMuPDF (fitz)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import TypedDict

import fitz  # PyMuPDF

from app.config import settings
from app.exceptions import ExtractionError


class PageRecord(TypedDict):
    page: int
    text: str


# Common noise patterns in textbooks
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.IGNORECASE)
_HYPHEN_WRAP_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _sort_blocks_reading_order(
    blocks: list[tuple[float, float, float, float, str, int, int]],
    page_width: float,
) -> list[str]:
    """Sort text blocks in natural reading order, handling two-column layouts.

    Blocks whose horizontal span stays within the left half or right half of the
    page are grouped into left column then right column; full-width blocks
    (like titles or spanning figures) are ordered by vertical position.
    """
    text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]
    if not text_blocks:
        return []

    mid_x = page_width / 2.0
    left_col: list[tuple[float, float, str]] = []
    right_col: list[tuple[float, float, str]] = []
    full_width: list[tuple[float, float, str]] = []

    for x0, y0, x1, _y1, text, _bno, _btype in text_blocks:
        width = x1 - x0
        if width > page_width * 0.65 or (x0 < mid_x * 0.85 and x1 > mid_x * 1.15):
            full_width.append((y0, x0, text))
        elif x0 < mid_x:
            left_col.append((y0, x0, text))
        else:
            right_col.append((y0, x0, text))

    # If there is no meaningful right column, treat as single-column top-to-bottom
    if not right_col:
        combined = sorted(full_width + left_col, key=lambda b: (round(b[0], 1), round(b[1], 1)))
        return [b[2] for b in combined]

    # Two-column layout: sort each column top-to-bottom, interleave full-width headers
    left_col.sort(key=lambda b: (round(b[0], 1), round(b[1], 1)))
    right_col.sort(key=lambda b: (round(b[0], 1), round(b[1], 1)))
    full_width.sort(key=lambda b: (round(b[0], 1), round(b[1], 1)))

    ordered: list[str] = []
    top_headers = [b[2] for b in full_width if b[0] < (left_col[0][0] if left_col else float("inf"))]
    bottom_footers = [b[2] for b in full_width if b[0] >= (left_col[0][0] if left_col else float("inf"))]

    ordered.extend(top_headers)
    ordered.extend(b[2] for b in left_col)
    ordered.extend(b[2] for b in right_col)
    ordered.extend(bottom_footers)
    return ordered


def clean_page_text(raw_text: str, repeated_lines: set[str] | None = None) -> str:
    """Clean extracted page text: fix line wraps, remove page numbers and duplicates."""
    if not raw_text:
        return ""

    # Fix hyphenated line wraps: "vibra-\ntion" -> "vibration"
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", raw_text)

    lines = text.splitlines()
    cleaned_lines: list[str] = []
    prev_line: str | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Drop standalone page numbers
        if _PAGE_NUMBER_RE.match(stripped):
            continue

        # Drop repeated running headers/footers
        if repeated_lines and stripped in repeated_lines:
            continue

        # Drop immediate duplicate lines (e.g., repeated bold shadow text)
        if stripped == prev_line:
            continue

        cleaned_lines.append(_MULTI_SPACE_RE.sub(" ", stripped))
        prev_line = stripped

    joined = "\n".join(cleaned_lines).strip()
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined


def extract_pdf_pages(pdf_path: str | Path, max_pages: int | None = None) -> list[PageRecord]:
    """Extract and clean text page-by-page from a PDF file.

    Raises ExtractionError for corrupted, empty, oversized, or scanned PDFs.
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise ExtractionError(f"PDF file not found: {path}")

    limit = max_pages if max_pages is not None else settings.max_pdf_pages

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ExtractionError(f"Failed to open PDF (corrupted or invalid format): {exc}") from exc

    try:
        if doc.page_count == 0:
            raise ExtractionError("The uploaded PDF has 0 pages.")
        if doc.page_count > limit:
            raise ExtractionError(f"PDF has {doc.page_count} pages, exceeding the limit of {limit} pages.")

        raw_pages: list[tuple[int, str]] = []
        edge_line_counts: Counter[str] = Counter()

        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            blocks = page.get_text("blocks")
            ordered_blocks = _sort_blocks_reading_order(blocks, page.rect.width)
            raw_text = "\n".join(ordered_blocks)
            raw_pages.append((idx + 1, raw_text))

            # Track first/last non-empty lines to detect running headers/footers
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            if lines:
                edge_line_counts[lines[0]] += 1
                if len(lines) > 1:
                    edge_line_counts[lines[-1]] += 1

        # Lines appearing at page edges on >= 40% of pages (and at least 3 pages) are headers/footers
        threshold = max(3, int(doc.page_count * 0.4))
        repeated_lines = {
            ln for ln, count in edge_line_counts.items() if count >= threshold and len(ln) <= 120
        }

        records: list[PageRecord] = []
        for page_num, raw_text in raw_pages:
            cleaned = clean_page_text(raw_text, repeated_lines=repeated_lines)
            if cleaned:
                records.append({"page": page_num, "text": cleaned})

        if not records:
            raise ExtractionError(
                "No extractable text found in PDF. Scanned image-only PDFs are not supported in core mode."
            )

        return records
    finally:
        doc.close()
