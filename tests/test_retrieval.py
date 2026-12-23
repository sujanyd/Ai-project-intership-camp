"""Unit tests for Top-K retrieval, threshold gating, and refusal behavior."""

from pathlib import Path
import numpy as np

from app.llm import embed
from app.rag import REFUSAL_MESSAGE, answer_question, retrieve_top_k
from app.store import save_topic


def test_retrieve_top_k_and_threshold(tmp_path: Path):
    chunks = [
        {"id": "c001", "text": "Sound is produced by vibrating objects.", "pages": [1], "section": "Production"},
        {"id": "c002", "text": "Photosynthesis occurs in plant chloroplasts.", "pages": [2], "section": "Biology"},
    ]
    vecs = embed([c["text"] for c in chunks], use_fake=True)
    save_topic("sound_test", chunks, vecs, "hash1", 2, topics_dir=tmp_path)

    res = answer_question("sound_test", "How is sound produced by vibrating objects?", min_sim=0.1, topics_dir=tmp_path, use_fake=True)
    assert res["refused"] is False
    assert len(res["sources"]) >= 1
    assert res["sources"][0]["id"] == "c001"


def test_refusal_when_below_threshold(tmp_path: Path):
    chunks = [{"id": "c001", "text": "Sound is produced by vibrating objects.", "pages": [1], "section": "Production"}]
    vecs = embed([c["text"] for c in chunks], use_fake=True)
    save_topic("sound_test", chunks, vecs, "hash1", 1, topics_dir=tmp_path)

    res = answer_question("sound_test", "What is quantum chromodynamics?", min_sim=0.99, topics_dir=tmp_path, use_fake=True)
    assert res["refused"] is True
    assert res["answer"] == REFUSAL_MESSAGE
    assert res["sources"] == []
