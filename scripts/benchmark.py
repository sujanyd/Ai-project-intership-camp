"""Latency benchmark for retrieval and end-to-end RAG."""

from __future__ import annotations

import statistics
import sys
import time

from app.rag import answer_question


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.benchmark <topicId>")
        sys.exit(1)

    topic_id = sys.argv[1]
    questions = ["How is sound produced?", "What is an echo?", "What is the unit of frequency?"]
    times = []
    for q in questions:
        t0 = time.perf_counter()
        answer_question(topic_id, q)
        times.append(time.perf_counter() - t0)
    print(f"Runs: {len(times)}, Mean: {statistics.mean(times):.3f}s, Max: {max(times):.3f}s")


if __name__ == "__main__":
    main()
