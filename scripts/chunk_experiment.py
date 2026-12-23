"""Chunk-size experiment comparing 80, 140, and 250 word targets on a PDF."""

from __future__ import annotations

import sys
import time

from app.chunker import chunk_pages
from app.extract import extract_pdf_pages


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.chunk_experiment <path/to/chapter.pdf>")
        sys.exit(1)

    pages = extract_pdf_pages(sys.argv[1])
    for size in (80, 140, 250):
        overlap = max(10, int(size * 0.2))
        t0 = time.perf_counter()
        chunks = chunk_pages(pages, target_words=size, overlap_words=overlap)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"target={size} overlap={overlap} -> chunks={len(chunks)} ({elapsed:.2f} ms)")


if __name__ == "__main__":
    main()
