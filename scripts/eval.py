"""Evaluate refusal recall, false refusal rate, image accuracy, and latency on golden.json."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from app.images import select_image
from app.rag import answer_question


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.eval <topicId>")
        sys.exit(1)

    topic_id = sys.argv[1]
    golden = json.loads((Path(__file__).resolve().parent.parent / "tests" / "golden.json").read_text())

    latencies: list[float] = []
    out_total = out_refused = 0
    in_total = in_refused = 0
    img_total = img_correct = 0

    for item in golden:
        t0 = time.perf_counter()
        res = answer_question(topic_id, item["question"])
        img = select_image(item["question"], res["answer"], topic_id, refused=res["refused"])
        latencies.append(time.perf_counter() - t0)

        if item["in_scope"]:
            in_total += 1
            if res["refused"]:
                in_refused += 1
        else:
            out_total += 1
            if res["refused"]:
                out_refused += 1

        if item["expected_image"] is not None:
            img_total += 1
            if img and img["filename"] == item["expected_image"]:
                img_correct += 1

    print(f"Refusal Recall:     {out_refused}/{out_total} ({(out_refused/max(1,out_total))*100:.1f}%)")
    print(f"False Refusal Rate: {in_refused}/{in_total} ({(in_refused/max(1,in_total))*100:.1f}%)")
    print(f"Image Accuracy:     {img_correct}/{img_total} ({(img_correct/max(1,img_total))*100:.1f}%)")
    print(f"Avg Latency:        {statistics.mean(latencies):.2f}s (p95={sorted(latencies)[int(0.95*len(latencies))-1]:.2f}s)")


if __name__ == "__main__":
    main()
