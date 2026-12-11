"""What kinds of error a reader makes on the 974 dev pages: wrong letters, missed or added stretches, loops, order.

    uv run --with rapidfuzz python runs/htr/rlvr/error_split.py [EVAL_DIR]

EVAL_DIR is an eval_pilot.sh output read with DATA=.../data_dev_all (default: the published RL reader's,
full_1206_2231 step 1024). Every figure is in points of CER (edits per 100 truth characters). A run of RUN or more
missed (or added) characters in a row is a missed (or added) stretch of text; shorter runs are letter-level.
Pages the score table marks looped or capped are counted apart, whole. "Order" is ordered minus order-free edits.
"""

import csv
import json
import sys

from rapidfuzz.distance import Levenshtein

RUN = 15
EVAL = sys.argv[1] if len(sys.argv) > 1 else "/mnt/scratch/gabriel/htr/rlvr/eval/full_1206_2231_s1024_dev974"
TRUTH = "/mnt/scratch/gabriel/htr/rlvr/data_dev_all/monitor.jsonl"

source = open("runs/htr/rlvr/analyse_pilot.py").read().split("\n")
scope: dict = {}
exec("\n".join(line for line in source if line.startswith(("import", "from", "TABLE", "LAYOUT", "def text"))), scope)
text = scope["text"]  # the same visible text analyse_pilot.py compares


def rows(path):
    return [json.loads(line) for line in open(path).read().split("\n") if line.strip()]


scores = {r["id"]: r for r in csv.DictReader(open(f"{EVAL}/scores/hf_norepeat10.monitor.tsv"), delimiter="\t")}
reads = {r["id"]: text(r["raw"]) for r in rows(f"{EVAL}/reads/hf_norepeat10.monitor.jsonl")}
truth = {r["id"]: text(r["target"]) for r in rows(TRUTH)}
ids = [i for i in scores if i in reads and i in truth]
chars = sum(len(truth[i]) for i in ids)
total = dict.fromkeys(("replace", "delete_short", "delete_long", "insert_short", "insert_long"), 0)
loop_pages = loop_edits = recount = 0
for i in ids:
    ops = Levenshtein.editops(truth[i], reads[i])
    recount += len(ops)
    if scores[i]["looped"] != "0" or scores[i]["capped"] != "0":
        loop_pages += 1
        loop_edits += len(ops)
        continue
    k = 0
    while k < len(ops):
        op, j = ops[k], k
        if op.tag == "replace":
            total["replace"] += 1
            k += 1
            continue
        while j + 1 < len(ops) and ops[j + 1].tag == op.tag and (
            ops[j + 1].src_pos == ops[j].src_pos + 1 if op.tag == "delete" else ops[j + 1].dest_pos == ops[j].dest_pos + 1
        ):
            j += 1
        total[f"{op.tag}_{'long' if j - k + 1 >= RUN else 'short'}"] += j - k + 1
        k = j + 1
edits = sum(int(scores[i]["edits"]) for i in ids)
free = sum(int(scores[i]["edits_unordered"]) for i in ids)
points = lambda n: f"{100 * n / chars:.2f}"  # noqa: E731
print(f"pages {len(ids)}, CER {points(edits)} % (recount {points(recount)}), order-free {points(free)} %")
print(f"order: {points(edits - free)}; loop or capped pages: {loop_pages}, their errors {points(loop_edits)}")
for name, n in total.items():
    print(f"  {name:13s} {points(n)}")
by_edits = sorted(ids, key=lambda i: -int(scores[i]["edits"]))
for n in (10, 50):
    print(f"worst {n} pages hold {100 * sum(int(scores[i]['edits']) for i in by_edits[:n]) / edits:.0f} % of the errors")
