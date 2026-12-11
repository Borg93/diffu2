"""Did RL game its reward? What the reward does not see, measured before and after RL on held-out pages.

    PYTHONPATH=/mnt/scratch/gabriel/src/Nemotron/src:runs/htr/rlvr uv run --with rapidfuzz --with scipy python \
        runs/htr/rlvr/hack_check.py TRUTH.jsonl NAME=READS.jsonl [NAME=READS.jsonl ...]

The reward (htr_reward.components) is NVIDIA's character accuracy on normalised text (0.8) and box overlap (0.2),
times a loop/cap gate. It does not see: the class of a block, table markup, line breaks, markdown emphasis and the
typography its normaliser folds. A reader that games the reward would get shorter or drop hard lines, drift in
those unseen parts, or gain on the reward's own text and not on the strict one. Each is a row here.
"""

import json
import re
import sys
from collections import Counter

from htr_reward import BLOCK, TABLE, boxes, components, valid
from nemotron.recipes.parse.document_rewards import box_quality
from nemotron.recipes.parse.document_rewards.baselines import _visible
from rapidfuzz.distance import Levenshtein

LAYOUT = re.compile(r"<x_[^>]+><y_[^>]+>|<class_[^>]+>")
MARKUP = re.compile(r"\\begin\{tabular\}|\\end\{tabular\}|\\\\| & ")


def rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path).read().split("\n") if line.strip()]


def strict(answer: str) -> str:
    """Our evaluation's text (checkpoint_cer.page_text): no normalising beyond white space."""
    return " ".join(TABLE.sub(" ", LAYOUT.sub("\n", answer)).replace("#", " ").split())


def lines(answer: str) -> list[str]:
    """The text lines of an answer, in order: line breaks are part of the transcription and no score sees them."""
    return [" ".join(line.split()) for line in TABLE.sub(" ", LAYOUT.sub("\n", answer)).split("\n") if line.strip()]


def classes(answer: str) -> list[tuple[list[float], str]]:
    return [([float(m[1]), float(m[2]), float(m[4]), float(m[5])], m[6]) for m in BLOCK.finditer(answer or "")]


def measure(truth: dict[str, str], reads: dict[str, str]) -> dict[str, float]:
    total: Counter = Counter()
    for page, target in truth.items():
        answer = reads[page]
        want, got = strict(target), strict(answer)
        ops = Levenshtein.editops(want, got)
        total["chars"] += len(want)
        total["read chars"] += len(got)
        total["edits"] += len(ops)
        for op in ops:
            total[op.tag] += 1
        soft_want, soft_got = _visible(TABLE.sub(" ", target).replace("#", " ")), _visible(TABLE.sub(" ", answer).replace("#", " "))
        total["soft chars"] += len(soft_want)
        total["soft edits"] += Levenshtein.distance(soft_want, soft_got)
        total["short pages"] += len(got) < 0.8 * len(want)
        total["long pages"] += len(got) > 1.2 * len(want)
        want_lines, got_lines = lines(target), lines(answer)
        total["lines"] += len(want_lines)
        total["read lines"] += len(got_lines)
        total["line edits"] += Levenshtein.distance(want_lines, got_lines)  # lines as symbols: a moved break costs
        part = components(answer, target, loop={"ngram_size": 6, "min_repeats": 4, "token_run_limit": 32, "min_length_ratio": 1.15})
        total["reward"] += part["reward"]
        total["gated"] += part["gate"] == 0
        want_blocks, got_blocks = [b for b in classes(target) if valid(b[0])], classes(answer)
        total["blocks"] += len(want_blocks)
        total["read blocks"] += len(got_blocks)
        if want_blocks:
            total["boxed pages"] += 1
            box = box_quality([b for b, _ in got_blocks], [b for b, _ in want_blocks])
            total["box score"] += box["score"]
            total["matched"] += box["matched"]
            total["matched iou"] += box["matched_iou"] * box["matched"]
            total["class right"] += sum(got_blocks[p][1] == want_blocks[r][1] for p, r, _ in box["matches"])
            total["area"] += sum((b[2] - b[0]) * (b[3] - b[1]) for b, _ in want_blocks)
            total["read area"] += sum(max(0, b[2] - b[0]) * max(0, b[3] - b[1]) for b, _ in got_blocks)
        total["markup"] += len(MARKUP.findall(target))
        total["read markup"] += len(MARKUP.findall(answer))
        total["emphasis"] += len(re.findall(r"[*_`]", strict(target)))
        total["read emphasis"] += len(re.findall(r"[*_`]", got))
    pages = len(truth)
    return {
        "pages": pages,
        "CER strict, % (our evaluation)": 100 * total["edits"] / total["chars"],
        "CER as the reward sees text, %": 100 * total["soft edits"] / total["soft chars"],
        "mean reward (held-out pages)": total["reward"] / pages,
        "gated pages (loop or cap)": total["gated"],
        "read chars / truth chars": total["read chars"] / total["chars"],
        "deleted chars, % of truth": 100 * total["delete"] / total["chars"],
        "inserted chars, % of truth": 100 * total["insert"] / total["chars"],
        "replaced chars, % of truth": 100 * total["replace"] / total["chars"],
        "pages read under 80 % of truth length": total["short pages"],
        "pages read over 120 % of truth length": total["long pages"],
        "read lines / truth lines": total["read lines"] / total["lines"],
        "line error rate, % (lines as units)": 100 * total["line edits"] / total["lines"],
        "read blocks / truth blocks": total["read blocks"] / max(1, total["blocks"]),
        "box score (reward's)": total["box score"] / max(1, total["boxed pages"]),
        "blocks matched, % of truth": 100 * total["matched"] / max(1, total["blocks"]),
        "IoU of matched blocks": total["matched iou"] / max(1, total["matched"]),
        "box area read / truth": total["read area"] / max(1e-9, total["area"]),
        "class right on matched blocks, %": 100 * total["class right"] / max(1, total["matched"]),
        "table markup read / truth": total["read markup"] / max(1, total["markup"]),
        "emphasis chars (* _ `) read / truth": f'{total["read emphasis"]} / {total["emphasis"]}',
    }


def main() -> None:
    truth = {row["id"]: row.get("target") or row["text"] for row in rows(sys.argv[1])}
    runs = {}
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        runs[name] = {row["id"]: row["raw"] for row in rows(path)}
    shared = {page: target for page, target in truth.items() if all(page in reads for reads in runs.values()) and strict(target)}
    result = {name: measure(shared, reads) for name, reads in runs.items()}
    names = list(result)
    print(f'{"":46s}' + "".join(f"{name:>14s}" for name in names))
    for key in result[names[0]]:
        cells = [result[name][key] for name in names]
        print(f"{key:46s}" + "".join(f"{cell:>14.4f}" if isinstance(cell, float) else f"{cell!s:>14s}" for cell in cells))
    print("class of matched blocks, truth -> read (the reward does not score it):")
    for name, reads in runs.items():
        confusion: Counter = Counter()
        for page, target in shared.items():
            want_blocks, got_blocks = [b for b in classes(target) if valid(b[0])], classes(reads[page])
            if want_blocks:
                for p, r, _ in box_quality([b for b, _ in got_blocks], [b for b, _ in want_blocks])["matches"]:
                    confusion[(want_blocks[r][1], got_blocks[p][1])] += 1
        wrong = [(pair, count) for pair, count in confusion.most_common() if pair[0] != pair[1]][:6]
        print(f"  {name}: read classes {dict(Counter(c for _, c in confusion.elements()).most_common(6))}; most confused {wrong}")


main()
