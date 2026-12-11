import json, re, sys
from htr_reward import components, TABLE
from nemotron.recipes.parse.document_rewards.baselines import _visible
from rapidfuzz.distance import Levenshtein as L
rows=lambda p:[json.loads(l) for l in open(p).read().split("\n") if l.strip()]
LAYOUT=re.compile(r"<x_[^>]+><y_[^>]+>|<class_[^>]+>")
strict=lambda a:" ".join(TABLE.sub(" ",LAYOUT.sub("\n",a)).replace("#"," ").split())
E_="/mnt/scratch/gabriel/htr/rlvr/eval"
truth={r["id"]:r["target"] for r in rows("/mnt/scratch/gabriel/htr/rlvr/data_dev_all/monitor.jsonl")}
a={r["id"]:r["raw"] for r in rows(f"{E_}/sft_dev974/reads/hf_norepeat10.monitor.jsonl")}
b={r["id"]:r["raw"] for r in rows(f"{E_}/full_1206_2231_s1024_dev974/reads/hf_norepeat10.monitor.jsonl")}
rule={"ngram_size":6,"min_repeats":4,"token_run_limit":32,"min_length_ratio":1.15}
quad={"reward up, edits down":0,"reward up, edits up":0,"reward down, edits down":0,"reward down, edits up":0,"either unchanged":0}
dt=db=0; det=[0,0]; loop=[0,0]; n=0; odd=[]
for i,t in truth.items():
    ca,cb=components(a[i],t,loop=rule),components(b[i],t,loop=rule)
    ea,eb=L.distance(strict(t),strict(a[i])),L.distance(strict(t),strict(b[i]))
    dr,de=cb["reward"]-ca["reward"],eb-ea
    w=0.8 if ca["boxes"]>=0 else 1.0
    if ca["gate"] and cb["gate"]:
        dt+=w*(cb["text"]-ca["text"]); db+=(0.2*(cb["boxes"]-ca["boxes"]) if ca["boxes"]>=0 else 0)
    det[0]+=ca["loop_detected"]; det[1]+=cb["loop_detected"]; loop[0]+=ca["looped"]; loop[1]+=cb["looped"]; n+=1
    if abs(dr)<1e-9 or de==0: quad["either unchanged"]+=1
    else:
        k=f"reward {'up' if dr>0 else 'down'}, edits {'down' if de<0 else 'up'}"; quad[k]+=1
        if dr>0 and de>0: odd.append((round(dr,4),de,i,round(cb["text"]-ca["text"],4),round(cb["boxes"]-ca["boxes"],4)))
print("pages",n,quad)
print(f"mean reward change on ungated pages: from text {dt/n:+.5f}, from boxes {db/n:+.5f}")
print("detector says loop (before, after):",det,"; counted as loop after the 1.15 length rule:",loop)
print("reward up but more character errors (reward change, extra edits, page, text part, box part):"); [print("  ",o) for o in sorted(odd,key=lambda o:-o[1])[:10]]
print("normaliser test:", repr(_visible("Anders _ _ _ _ Persson *x* __ a_b _ 5")), "|", repr(_visible("ſ ½ ä ö å 1:o ¬ — „ ")))
