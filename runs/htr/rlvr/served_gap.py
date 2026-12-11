import json, sys
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0, "packages/htr_train/src")
from diffu_htr_train.nemotron_parse.checkpoint_cer import page_text
rows = lambda p: [json.loads(l) for l in open(p).read().split("\n") if l.strip()]
PARTIAL = {"e6e45ddcae8c_right", "4c7c6e97ab16_left"}
truth = {r["id"]: page_text(r["text"]) for r in rows("runs/htr/test_read_old_pipeline/pages.jsonl") if r["id"] not in PARTIAL and page_text(r["text"])}
sub = {r["id"]: r["subset"] for r in rows("runs/htr/test_read_old_pipeline/pages.jsonl")}
served = {r["id"]: r for r in rows("/mnt/scratch/gabriel/htr/draft/runs/more/reads_none_k0_c1.jsonl")}
hf = {r["id"]: r for r in rows("/mnt/scratch/gabriel/htr/rlvr/eval/full_1206_2231_s1024/reads/hf_norepeat10.test.jsonl")}
ids = [i for i in truth if i in served and i in hf]
chars = sum(len(truth[i]) for i in ids)
es = {i: L.distance(page_text(served[i]["raw"]), truth[i]) for i in ids}
eh = {i: L.distance(page_text(hf[i]["raw"]), truth[i]) for i in ids}
print(f"{len(ids)} pages, {chars} chars; served vLLM {100*sum(es.values())/chars:.2f} %, Transformers {100*sum(eh.values())/chars:.2f} %; gap {sum(es.values())-sum(eh.values())} edits")
gap = sorted(ids, key=lambda i: eh[i] - es[i])
print("pages where the served reader is worst against Transformers:")
for i in gap[:10]:
    s = served[i]; t = page_text(s["raw"])
    print(f"  {i:22s} {sub[i][:34]:34s} truth {len(truth[i]):5d} ch | served {es[i]:5d} edits, {s['tokens']:>5} tok, {s['finish']:6s}, read {len(t):5d} ch | hf {eh[i]:4d} edits, {hf[i].get('tokens','?')} tok")
top = gap[:6]
print(f"the 6 worst pages hold {sum(es[i]-eh[i] for i in top)} of the {sum(es.values())-sum(eh.values())} edits of gap")
rest = [i for i in ids if i not in top]
c2 = sum(len(truth[i]) for i in rest)
print(f"without them: served {100*sum(es[i] for i in rest)/c2:.2f} %, Transformers {100*sum(eh[i] for i in rest)/c2:.2f} %")
print("served better on", sum(es[i] < eh[i] for i in ids), "pages, worse on", sum(es[i] > eh[i] for i in ids), ", same on", sum(es[i] == eh[i] for i in ids))
for i in top[:4]:
    t = page_text(served[i]["raw"]); print(f"\n--- {i} served tail: ...{t[-300:]!r}")
