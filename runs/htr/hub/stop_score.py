import json, sys, glob, os
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0, "packages/htr_train/src")
from diffu_htr_train.nemotron_parse.checkpoint_cer import page_text
rows = lambda p: [json.loads(l) for l in open(p).read().split("\n") if l.strip()]
PARTIAL = {"e6e45ddcae8c_right", "4c7c6e97ab16_left"}
truth = {r["id"]: page_text(r["text"]) for r in rows("runs/htr/test_read_old_pipeline/pages.jsonl") if r["id"] not in PARTIAL and page_text(r["text"])}
hf = {r["id"]: r for r in rows("/mnt/scratch/gabriel/htr/rlvr/eval/full_1206_2231_s1024/reads/hf_norepeat10.test.jsonl")}
truth = {i: t for i, t in truth.items() if i in hf}; chars = sum(len(t) for t in truth.values())
WATCH = ["559df35e3633_right", "b071d8c1718e_right", "119e4b1f7578_right"]
print(f"{'Transformers (no 10-gram twice)':34s} CER {100*sum(L.distance(page_text(hf[i]['raw']), truth[i]) for i in truth)/chars:.2f} %  | watch pages edits", [L.distance(page_text(hf[i]['raw']), truth[i]) for i in WATCH])
for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    r = {x["id"]: x for x in rows(f) if "raw" in x}
    if not r:  # not a file of readings (a results table beside them)
        continue
    e = {i: L.distance(page_text(r[i]["raw"]), truth[i]) for i in truth}
    bad = [(i[:8], r[i]["finish"], r[i]["tokens"]) for i in r if r[i]["finish"] != "stop"]
    rest = sum(e[i] for i in truth if i not in WATCH); c2 = sum(len(truth[i]) for i in truth if i not in WATCH)
    print(f"{os.path.basename(f)[:-6]:34s} CER {100*sum(e.values())/chars:.2f} %  | watch pages edits {[e[i] for i in WATCH]} | other 192 pages {100*rest/c2:.2f} % | not stopped {bad}")
