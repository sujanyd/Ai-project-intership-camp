"""Unit tests for NumPy + JSON vector store."""

from pathlib import Path
import numpy as np
import pytest

from app.exceptions import StoreCorruptionError, TopicNotFoundError
from app.store import load_topic, save_topic, validate_topic_id


def test_save_and_load_topic_roundtrip(tmp_path: Path):
    chunks = [{"id": "c001", "text": "Sound is vibration.", "pages": [1], "section": "Intro"}]
    vectors = np.ones((1, 768), dtype=np.float32)
    save_topic("sound_ch1", chunks, vectors, "abc123", 1, topics_dir=tmp_path)

    loaded_chunks, loaded_vecs, meta = load_topic("sound_ch1", topics_dir=tmp_path)
    assert loaded_chunks == chunks
    assert loaded_vecs.shape == (1, 768)
    assert meta["pages"] == 1


def test_path_traversal_rejected():
    with pytest.raises(TopicNotFoundError):
        validate_topic_id("../etc/passwd")


def test_corrupted_dimension_detected(tmp_path: Path):
    chunks = [{"id": "c001", "text": "Sound", "pages": [1], "section": "Intro"}]
    vectors = np.ones((1, 768), dtype=np.float32)
    save_topic("bad_topic", chunks, vectors, "abc", 1, topics_dir=tmp_path)
    np.save(tmp_path / "bad_topic" / "vectors.npy", np.ones((1, 10), dtype=np.float32))
    with pytest.raises(StoreCorruptionError):
        load_topic("bad_topic", topics_dir=tmp_path)
