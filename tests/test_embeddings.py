"""Unit tests for embeddings, L2 normalization, and error handling."""

import numpy as np
import pytest

from app.llm import embed, l2_normalize


def test_l2_normalize_unit_length_and_zero_vector():
    v = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(v)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.allclose(normed[1], [0.0, 0.0])


def test_embed_fake_mode_shape_dtype_and_normalization():
    vecs = embed(["Sound is produced by vibrations.", "Echo is reflected sound."], use_fake=True)
    assert vecs.dtype == np.float32
    assert vecs.shape == (2, 768)
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-5)


def test_embed_empty_input():
    vecs = embed([], use_fake=True)
    assert vecs.shape == (0, 768)
