"""NumPy + JSON vector persistence with path-traversal protection and atomic writes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.chunker import ChunkRecord
from app.config import settings
from app.exceptions import StoreCorruptionError, TopicNotFoundError

_TOPIC_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def validate_topic_id(topic_id: str) -> str:
    """Validate topic_id to prevent path traversal and invalid filesystem names."""
    if not topic_id or not _TOPIC_ID_RE.match(topic_id):
        raise TopicNotFoundError(f"Invalid topicId: {topic_id!r}")
    return topic_id


def compute_file_hash(file_path: str | Path) -> str:
    """Compute SHA-256 hash of an uploaded PDF."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".npy")
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, np.asarray(arr, dtype=np.float32))
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def save_topic(
    topic_id: str,
    chunks: list[ChunkRecord],
    vectors: np.ndarray,
    document_hash: str,
    pages_count: int,
    topics_dir: Path | None = None,
) -> Path:
    """Persist chunks, float32 vectors, and metadata for a topic atomically."""
    validate_topic_id(topic_id)
    if len(chunks) != vectors.shape[0]:
        raise ValueError("Number of chunks must match number of embedding rows.")

    base = topics_dir or settings.topics_dir
    topic_path = (base / topic_id).resolve()
    if not str(topic_path).startswith(str(base.resolve())):
        raise TopicNotFoundError("Path traversal detected.")

    topic_path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "topicId": topic_id,
        "embed_model": settings.embed_model,
        "embedding_dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "document_hash": document_hash,
        "pages": pages_count,
        "chunks": len(chunks),
        "chunk_config": {
            "target_words": settings.chunk_target_words,
            "overlap_words": settings.chunk_overlap_words,
            "min_words": settings.chunk_min_words,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    _atomic_write_json(topic_path / "chunks.json", chunks)
    _atomic_write_npy(topic_path / "vectors.npy", vectors)
    _atomic_write_json(topic_path / "metadata.json", metadata)
    return topic_path


def load_topic(
    topic_id: str,
    topics_dir: Path | None = None,
) -> tuple[list[ChunkRecord], np.ndarray, dict[str, Any]]:
    """Load and validate chunks, vectors, and metadata for a topic."""
    validate_topic_id(topic_id)
    base = topics_dir or settings.topics_dir
    topic_path = (base / topic_id).resolve()
    if not str(topic_path).startswith(str(base.resolve())) or not topic_path.exists():
        raise TopicNotFoundError(f"Topic not found: {topic_id}")

    chunks_file = topic_path / "chunks.json"
    vectors_file = topic_path / "vectors.npy"
    meta_file = topic_path / "metadata.json"

    if not (chunks_file.exists() and vectors_file.exists() and meta_file.exists()):
        raise StoreCorruptionError(f"Missing index files for topic {topic_id}")

    try:
        chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        vectors = np.load(vectors_file, allow_pickle=False)
    except Exception as exc:
        raise StoreCorruptionError(f"Corrupted index files for topic {topic_id}: {exc}") from exc

    if not isinstance(chunks, list) or vectors.ndim != 2 or len(chunks) != vectors.shape[0]:
        raise StoreCorruptionError(
            f"Vector/chunk count mismatch for topic {topic_id}: {len(chunks)} vs {vectors.shape}"
        )

    expected_dim = metadata.get("embedding_dim")
    if expected_dim and vectors.shape[1] != expected_dim:
        raise StoreCorruptionError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {vectors.shape[1]}"
        )

    return chunks, np.asarray(vectors, dtype=np.float32), metadata
