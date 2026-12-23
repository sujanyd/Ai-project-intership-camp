"""Sentence-aware overlapping text chunker with page and section metadata."""

from __future__ import annotations

import re
from typing import TypedDict

from app.config import settings
from app.extract import PageRecord


class ChunkRecord(TypedDict):
    id: str
    text: str
    pages: list[int]
    section: str


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s+)?[A-Z][A-Za-z0-9 ,:\-]{2,70}$")


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.endswith(".") or len(stripped.split()) > 10:
        return False
    return bool(_HEADING_RE.match(stripped))


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Safely split a sentence that exceeds max_words into word-bounded pieces."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _extract_sentences_with_meta(pages: list[PageRecord]) -> list[tuple[str, int, str]]:
    """Return list of (sentence_text, page_number, section_name)."""
    items: list[tuple[str, int, str]] = []
    current_section = "Introduction"

    for record in pages:
        page_num = record["page"]
        for para in record["text"].split("\n\n"):
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            if not lines:
                continue
            if len(lines) == 1 and _is_heading(lines[0]):
                current_section = lines[0]
                continue
            if _is_heading(lines[0]) and len(lines) > 1:
                current_section = lines[0]
                body = " ".join(lines[1:])
            else:
                body = " ".join(lines)

            for sent in _SENTENCE_SPLIT_RE.split(body):
                sent = sent.strip()
                if sent:
                    items.append((sent, page_num, current_section))
    return items


def chunk_pages(
    pages: list[PageRecord],
    target_words: int | None = None,
    overlap_words: int | None = None,
    min_words: int | None = None,
) -> list[ChunkRecord]:
    """Chunk cleaned page records into sentence-aware overlapping chunks."""
    target = target_words if target_words is not None else settings.chunk_target_words
    overlap = overlap_words if overlap_words is not None else settings.chunk_overlap_words
    minimum = min_words if min_words is not None else settings.chunk_min_words

    if target <= 0:
        raise ValueError("target_words must be positive")
    if overlap < 0 or overlap >= target:
        raise ValueError("overlap_words must be >= 0 and < target_words")

    raw_items = _extract_sentences_with_meta(pages)
    if not raw_items:
        return []

    # Expand any oversized sentences so no single unit exceeds target_words
    units: list[tuple[str, int, str, int]] = []
    for sent, page_num, section in raw_items:
        for piece in _split_long_sentence(sent, target):
            wc = len(piece.split())
            if wc > 0:
                units.append((piece, page_num, section, wc))

    chunks: list[ChunkRecord] = []
    start_idx = 0
    n = len(units)

    while start_idx < n:
        end_idx = start_idx
        word_count = 0

        while end_idx < n and (word_count + units[end_idx][3] <= target or end_idx == start_idx):
            word_count += units[end_idx][3]
            end_idx += 1

        chunk_units = units[start_idx:end_idx]
        chunk_text = " ".join(u[0] for u in chunk_units).strip()
        chunk_pages_list = sorted({u[1] for u in chunk_units})
        chunk_section = chunk_units[0][2]

        if len(chunk_text.split()) >= minimum or not chunks:
            chunks.append(
                {
                    "id": f"c{len(chunks) + 1:03d}",
                    "text": chunk_text,
                    "pages": chunk_pages_list,
                    "section": chunk_section,
                }
            )
        elif chunks:
            # Merge tiny trailing fragment into the previous chunk
            prev = chunks[-1]
            prev["text"] = f"{prev['text']} {chunk_text}".strip()
            prev["pages"] = sorted(set(prev["pages"]) | set(chunk_pages_list))

        if end_idx >= n:
            break

        # Compute next start_idx by stepping back `overlap` words from end_idx
        overlap_acc = 0
        next_start = end_idx
        while next_start > start_idx + 1 and overlap_acc < overlap:
            next_start -= 1
            overlap_acc += units[next_start][3]

        # Guarantee forward progress to prevent infinite loops
        start_idx = max(next_start, start_idx + 1)

    return chunks
