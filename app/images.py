"""Automatic educational diagram retrieval using weighted question/answer/keyword scoring."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.llm import embed

_WORD_RE = re.compile(r"[a-z0-9]+")


def load_images_metadata(metadata_path: Path | None = None) -> list[dict[str, Any]]:
    path = metadata_path or settings.images_metadata_path
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _build_image_text(img: dict[str, Any]) -> str:
    keywords = ", ".join(img.get("keywords", []))
    return f"{img.get('title', '')}. Keywords: {keywords}. {img.get('description', '')}".strip()


def select_image(
    question: str,
    answer: str,
    topic_id: str,
    refused: bool = False,
    metadata_path: Path | None = None,
    min_sim: float | None = None,
    use_fake: bool | None = None,
) -> dict[str, Any] | None:
    """Select at most one relevant diagram using:
    score = 0.6 * question_sim + 0.4 * answer_sim + 0.03 * keyword_matches
    """
    if refused:
        return None

    all_images = load_images_metadata(metadata_path)
    # Topic isolation: only consider images associated with this topic (or matching 'sound' prefix)
    topic_images = [
        img
        for img in all_images
        if img.get("topic") == topic_id or topic_id.lower().startswith(str(img.get("topic", "")).lower())
    ]
    if not topic_images:
        return None

    threshold = min_sim if min_sim is not None else settings.img_min_sim

    img_texts = [_build_image_text(img) for img in topic_images]
    img_vecs = embed(img_texts, prefix="search_document:", use_fake=use_fake)

    q_vec = embed([question], prefix="search_query:", use_fake=use_fake)[0]
    a_vec = embed([answer[:500]], prefix="search_query:", use_fake=use_fake)[0]

    q_sims = img_vecs @ q_vec
    a_sims = img_vecs @ a_vec

    qa_tokens = set(_WORD_RE.findall(f"{question} {answer[:500]}".lower()))

    best_idx = -1
    best_score = -1.0

    for idx, img in enumerate(topic_images):
        kw_list = [k.lower() for k in img.get("keywords", [])]
        kw_matches = sum(1 for kw in kw_list if all(tok in qa_tokens for tok in _WORD_RE.findall(kw)))
        score = 0.6 * float(q_sims[idx]) + 0.4 * float(a_sims[idx]) + 0.03 * kw_matches
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0 or best_score < threshold:
        return None

    chosen = topic_images[best_idx]
    return {
        "id": chosen["id"],
        "filename": chosen["filename"],
        "title": chosen["title"],
        "url": f"/static/images/{chosen['filename']}",
        "score": round(best_score, 4),
    }
