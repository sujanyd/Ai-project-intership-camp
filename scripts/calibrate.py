"""Threshold calibration script comparing in-scope vs out-of-scope similarity scores."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app.rag import retrieve_top_k
from app.store import load_topic


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.calibrate <topicId>")
        sys.exit(1)

    topic_id = sys.argv[1]
    chunks, vectors, _ = load_topic(topic_id)
    golden = json.loads((Path(__file__).resolve().parent.parent / "tests" / "golden.json").read_text())

    in_scores: list[float] = []
    out_scores: list[float] = []

    for item in golden:
        _, top_score = retrieve_top_k(item["question"], chunks, vectors, min_sim=0.0)
        if item["in_scope"]:
            in_scores.append(top_score)
        else:
            out_scores.append(top_score)

    print(f"In-scope  (n={len(in_scores)}): min={min(in_scores):.4f}, max={max(in_scores):.4f}, avg={sum(in_scores)/len(in_scores):.4f}")
    print(f"Out-scope (n={len(out_scores)}): min={min(out_scores):.4f}, max={max(out_scores):.4f}, avg={sum(out_scores)/len(out_scores):.4f}")
    if max(out_scores) >= min(in_scores):
        print("WARNING: Distributions overlap; a single threshold cannot perfectly separate them.")


if __name__ == "__main__":
    main()
