"""The published Jev run exactly as its card shows (vLLM's offline classifier with the card's arguments, diffu's prompt
and renderer) on 2,000 seeded test pairs: that it loads, that the renderer redraws the stored renderings pixel for
pixel, and how well its scores separate the matching pairs from the rest (AUROC, ties averaged).

    CUDA_VISIBLE_DEVICES=2 packages/htr_train/envs/vllm/.venv/bin/python runs/htr/verify/check_jev.py REPO PAIRS [REVISION]

Also the accuracy at the threshold that separates these pairs best, and each pair's score in check_jev_<repo>.jsonl.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

from PIL import Image
from vllm import LLM, PoolingParams

from diffu_htr_train.jev.prompt import model_prompt
from diffu_htr_train.jev.render import render_text

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
CANDIDATE = re.compile(r"OCR text:\n(.*)\n<image>\n", re.S)


def auroc(scores: list[float], labels: list[int]) -> float:
    ranked = sorted(range(len(scores)), key=lambda k: scores[k])
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(ranked):
        end = start
        while end + 1 < len(ranked) and scores[ranked[end + 1]] == scores[ranked[start]]:
            end += 1
        for k in ranked[start : end + 1]:
            ranks[k] = (start + end) / 2 + 1
        start = end + 1
    positives = sum(labels)
    negatives = len(labels) - positives
    rank_sum = sum(rank for rank, label in zip(ranks, labels, strict=True) if label)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def main() -> None:
    repo, pairs = sys.argv[1], Path(sys.argv[2])
    revision = sys.argv[3] if len(sys.argv) > 3 else None
    # split at "\n" alone, not splitlines: a label may hold U+0085 or U+2028; blank lines skipped as before
    rows = [json.loads(line) for line in pairs.read_text(encoding="utf-8").split("\n") if line.strip()]
    draw = random.Random(0).sample(rows, min(2000, len(rows)))
    jev = LLM(
        model=repo, revision=revision, runner="pooling", convert="classify",
        hf_overrides={"num_labels": 2}, limit_mm_per_prompt={"image": 2},
    )
    prompts, redrawn = [], 0
    for row in draw:
        text = CANDIDATE.search(row["messages"][0]["content"]).group(1)
        crop = Image.open(row["images"][0]).convert("RGB")
        rendering = render_text(text, FONT, crop.size)
        redrawn += rendering.convert("RGB").tobytes() == Image.open(row["images"][1]).convert("RGB").tobytes()
        prompts.append({"prompt": model_prompt(text), "multi_modal_data": {"image": [crop, rendering]}})
    outputs = jev.classify(prompts, pooling_params=PoolingParams(use_activation=False))
    scores = [1 / (1 + math.exp(out.outputs.probs[0] - out.outputs.probs[1])) for out in outputs]
    labels = [int(row["label"]) for row in draw]
    match = [s for s, label in zip(scores, labels, strict=True) if label]
    other = [s for s, label in zip(scores, labels, strict=True) if not label]
    print(f"loaded {repo} with the card's arguments; {len(draw)} test pairs scored")
    print(f"renderings redrawn pixel for pixel: {redrawn} of {len(draw)}")
    print(f"AUROC {auroc(scores, labels):.4f}; mean score of a matching pair {sum(match) / len(match):.3f}, "
          f"of the others {sum(other) / len(other):.3f}; accuracy at 0.5 "
          f"{sum((s >= 0.5) == bool(label) for s, label in zip(scores, labels, strict=True)) / len(draw):.3f}")
    best = max(sorted(set(scores)), key=lambda c: sum((s >= c) == bool(lab) for s, lab in zip(scores, labels, strict=True)))
    hits = sum((s >= best) == bool(lab) for s, lab in zip(scores, labels, strict=True))
    print(f"best threshold on these pairs {best:.3f}: accuracy {hits / len(draw):.3f}")
    out = Path(__file__).with_name(f"check_jev_{repo.replace('/', '_')}{'_' + revision[:7] if revision else ''}.jsonl")
    out.write_text("".join(json.dumps({"label": lab, "score": s}) + "\n" for s, lab in zip(scores, labels, strict=True)))


if __name__ == "__main__":
    main()
