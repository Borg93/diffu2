"""Jev's scores of the 2,000 test pairs check_jev.py drew (its check_jev_<repo>.jsonl), by where each candidate came
from: the correct text against rule-made wrong candidates, and against the reader's own wrong readings. Writes the
card's table to runs/htr/final/jev_test.md.

    python runs/htr/verify/jev_by_origin.py SCORES.jsonl BASE_SCORES.jsonl
"""

import json
import random
import statistics
import sys
from pathlib import Path

PAIRS, META = Path("data/htr/jev_lines.test.jsonl"), Path("data/htr/jev_lines.test.meta.jsonl")


def split_rows(text: str) -> list[str]:
    """The rows of a JSON-lines text, split at "\\n" alone (not splitlines: a label may hold U+0085 or U+2028)."""
    return text.split("\n")[:-1] if text.endswith("\n") or not text else text.split("\n")


def auroc(matches: list[float], others: list[float]) -> float:
    wins = sum((m > o) + 0.5 * (m == o) for m in matches for o in others)
    return wins / (len(matches) * len(others))


def scores_of(path: str, labels: list[int]) -> list[float]:
    rows = [json.loads(line) for line in split_rows(Path(path).read_text())]
    if [row["label"] for row in rows] != labels:
        raise ValueError(f"{path}: not the scores of this draw")
    return [row["score"] for row in rows]


# split at "\n" alone, not splitlines: a label may hold U+0085 or U+2028; blank lines skipped as before
rows = [line for line in PAIRS.read_text(encoding="utf-8").split("\n") if line.strip()]
metas = [json.loads(line) for line in META.read_text(encoding="utf-8").split("\n") if line.strip()]
draw = random.Random(0).sample(range(len(rows)), 2000)  # check_jev.py's draw
labels = [int(json.loads(rows[i])["label"]) for i in draw]
origin = [metas[i]["candidate"].split(":")[0] for i in draw]
ours, base = scores_of(sys.argv[1], labels), scores_of(sys.argv[2], labels)
right = [s for s, o in zip(ours, origin, strict=True) if o == "gt"]
reader = [s for s, o, label in zip(ours, origin, labels, strict=True) if o == "reader" and not label]
rules = [s for s, o in zip(ours, origin, strict=True) if o in ("perturb", "swap")]
matches = [s for s, label in zip(ours, labels, strict=True) if label]
others = [s for s, label in zip(ours, labels, strict=True) if not label]
base_matches = [s for s, label in zip(base, labels, strict=True) if label]
base_others = [s for s, label in zip(base, labels, strict=True) if not label]
errors = [metas[i]["cer"] for i, o, label in zip(draw, origin, labels, strict=True) if o == "reader" and not label]
at_half = sum((s >= 0.5) == bool(label) for s, label in zip(ours, labels, strict=True)) / len(ours)
table = f"""On 2,000 pairs drawn from the test lines' pairs ({len(right)} correct transcriptions, {len(reader)} wrong readings by
the reader and {len(rules)} rule-made wrong candidates), scored in vLLM as below:

| | AUROC | At a threshold of 0.5 |
|---|---|---|
| All pairs | {auroc(matches, others):.3f} | {at_half:.1%} judged right |
| The correct text against rule-made wrong candidates | {auroc(right, rules):.3f} | {sum(s >= 0.5 for s in right) / len(right):.1%} of the correct kept, {sum(s < 0.5 for s in rules) / len(rules):.1%} of the wrong caught |
| The correct text against the reader's own wrong readings | {auroc(right, reader):.3f} | {sum(s < 0.5 for s in reader) / len(reader):.1%} of the wrong caught |

OpenBMB's checkpoint before this fine-tuning, given the same prompt and rendering (not the ones it was trained with),
scores an AUROC of {auroc(base_matches, base_others):.3f} on these pairs.

**It does not yet catch the reader's own mistakes.** They are small (a median CER of {statistics.median(errors):.0%}, a letter or two in a
line) and were 1.2 % of its training pairs (35,578 of 3.0 million). A threshold of 0.97 catches {sum(s < 0.97 for s in reader) / len(reader):.0%} of them
but rejects {sum(s < 0.97 for s in right) / len(right):.0%} of the correct texts. Use it for gross mismatches (another line's text, dropped or swapped words);
for the reader's near-misses it needs many more real misreadings to train on."""
Path("runs/htr/final/jev_test.md").write_text(table + "\n", encoding="utf-8")
print(table)
