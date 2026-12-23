"""Unit tests for sentence-aware overlapping chunker."""

from app.chunker import chunk_pages


def test_chunk_pages_overlap_and_cross_page_metadata():
    pages = [
        {"page": 2, "text": "Production of Sound\n" + " ".join([f"Sentence {i} explains vibration." for i in range(40)])},
        {"page": 3, "text": " ".join([f"Sentence {i} explains propagation." for i in range(40, 80)])},
    ]
    chunks = chunk_pages(pages, target_words=140, overlap_words=30, min_words=15)
    assert len(chunks) >= 2
    assert chunks[0]["id"] == "c001"
    assert chunks[0]["section"] == "Production of Sound"
    # Verify cross-page metadata is preserved
    all_pages = [p for c in chunks for p in c["pages"]]
    assert 2 in all_pages and 3 in all_pages
    # Verify overlap exists between consecutive chunks
    first_words = set(chunks[0]["text"].split()[-35:])
    second_words = set(chunks[1]["text"].split()[:35])
    assert len(first_words & second_words) > 0


def test_chunk_pages_long_sentence_and_no_empty_chunks():
    long_sentence = " ".join(["word"] * 300) + "."
    pages = [{"page": 1, "text": long_sentence}]
    chunks = chunk_pages(pages, target_words=140, overlap_words=30, min_words=15)
    assert len(chunks) >= 2
    assert all(len(c["text"].split()) >= 15 for c in chunks)
