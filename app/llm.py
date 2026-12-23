"""Ollama LLM & Embedding client with L2 normalization and deterministic fake mode."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import httpx
import numpy as np

from app.config import settings
from app.exceptions import ModelUnavailableError

_WORD_RE = re.compile(r"[a-z0-9]+")
_FAKE_DIM = 768


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array safely (zero vectors remain zero)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / safe_norms).astype(np.float32)


def _fake_embed_text(text: str, dim: int = _FAKE_DIM) -> np.ndarray:
    """Deterministic bag-of-words hashed embedding for plumbing tests ONLY.

    NOT suitable for evaluating real semantic quality.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _WORD_RE.findall(text.lower())
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h // dim) % 2 == 0 else -1.0
        vec[idx] += sign
    return l2_normalize(vec)


def embed(
    texts: list[str],
    prefix: str = "search_document:",
    use_fake: bool | None = None,
) -> np.ndarray:
    """Generate L2-normalized float32 embeddings for a list of texts.

    Uses Ollama's /api/embed endpoint with `nomic-embed-text` and task prefixes
    (`search_document:` or `search_query:`).
    """
    if not texts:
        return np.empty((0, _FAKE_DIM), dtype=np.float32)

    fake = settings.use_fake_models if use_fake is None else use_fake
    prefixed = [f"{prefix} {t}".strip() if prefix else t for t in texts]

    if fake:
        return np.vstack([_fake_embed_text(t) for t in prefixed]).astype(np.float32)

    url = f"{settings.ollama_base_url.rstrip('/')}/api/embed"
    payload = {"model": settings.embed_model, "input": prefixed}

    try:
        with httpx.Client(timeout=settings.ollama_timeout_seconds) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise ModelUnavailableError(f"Ollama embedding request failed: {exc}") from exc
    except Exception as exc:
        raise ModelUnavailableError(f"Invalid response from Ollama embed API: {exc}") from exc

    raw_embeddings = data.get("embeddings")
    if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
        raise ModelUnavailableError("Ollama returned unexpected embedding count or format.")

    arr = np.asarray(raw_embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ModelUnavailableError(f"Unexpected embedding shape: {arr.shape}")

    return l2_normalize(arr)


def generate_answer(
    system_prompt: str,
    user_prompt: str,
    temperature: float | None = None,
    num_ctx: int | None = None,
    use_fake: bool | None = None,
) -> str:
    """Generate an answer using Ollama's /api/chat endpoint with llama3.2:3b."""
    fake = settings.use_fake_models if use_fake is None else use_fake
    if fake:
        return _fake_generate(user_prompt)

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "num_ctx": settings.llm_num_ctx if num_ctx is None else num_ctx,
        },
    }

    try:
        with httpx.Client(timeout=settings.ollama_timeout_seconds) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise ModelUnavailableError(f"Ollama chat request failed: {exc}") from exc
    except Exception as exc:
        raise ModelUnavailableError(f"Invalid response from Ollama chat API: {exc}") from exc

    content = data.get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise ModelUnavailableError("Ollama returned an empty chat response.")
    return content.strip()


def _fake_generate(user_prompt: str) -> str:
    """Deterministic fake response for plumbing tests ONLY."""
    if "CONTEXT:" in user_prompt:
        ctx_part = user_prompt.split("CONTEXT:", 1)[1].split("QUESTION:", 1)[0].strip()
        first_line = ctx_part.splitlines()[0] if ctx_part else ""
        return f"Based on the textbook context: {first_line[:200]}"
    return "I couldn't find that in this chapter."


def check_ollama_health(use_fake: bool | None = None) -> dict[str, Any]:
    """Check whether Ollama is reachable and both required models are available."""
    fake = settings.use_fake_models if use_fake is None else use_fake
    if fake:
        return {
            "status": "ok",
            "ollama_reachable": False,
            "llm_model": settings.llm_model,
            "embed_model": settings.embed_model,
            "llm_available": True,
            "embed_available": True,
            "fake_mode": True,
            "details": {"note": "Running in deterministic fake-model mode for plumbing tests."},
        }

    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception as exc:
        return {
            "status": "degraded",
            "ollama_reachable": False,
            "llm_model": settings.llm_model,
            "embed_model": settings.embed_model,
            "llm_available": False,
            "embed_available": False,
            "fake_mode": False,
            "details": {"error": str(exc)},
        }

    llm_ok = any(m == settings.llm_model or m.startswith(f"{settings.llm_model}:") for m in models)
    embed_ok = any(m == settings.embed_model or m.startswith(f"{settings.embed_model}:") for m in models)
    return {
        "status": "ok" if (llm_ok and embed_ok) else "degraded",
        "ollama_reachable": True,
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "llm_available": llm_ok,
        "embed_available": embed_ok,
        "fake_mode": False,
        "details": {"installed_models": models},
    }
