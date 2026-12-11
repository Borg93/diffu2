import json, re
from rapidfuzz.distance import Levenshtein as L
rows=lambda p:[json.loads(l) for l in open(p).read().split("\n") if l.strip()]
TABLE=re.compile(r"\\begin\{tabular\}\{[^}]*\}|\\end\{tabular\}|\\linebreak\{\}|\\\\| & "); LAYOUT=re.compile(r"<x_[^>]+><y_[^>]+>|<class_[^>]+>")
strict=lambda a:" ".join(TABLE.sub(" ",LAYOUT.sub("\n",a)).replace("#"," ").split())
E_="/mnt/scratch/gabriel/htr/rlvr/eval"
dev=rows("/mnt/scratch/gabriel/htr/rlvr/data_dev_all/monitor.jsonl")
runs={"before":f"{E_}/sft_dev974/reads/hf_norepeat10.monitor.jsonl","RL":f"{E_}/full_1206_2231_s1024_dev974/reads/hf_norepeat10.monitor.jsonl"}
runs={k:{r["id"]:r["raw"] for r in rows(p)} for k,p in runs.items()}
tab=[r for r in dev if r["has_table"]]; txt=[r for r in dev if not r["has_table"]]
for name,part in (("all 974",dev),("954 without tables",txt),("20 table pages",tab)):
    c=sum(len(strict(r["target"])) for r in part)
    print(f"{name:20s} chars {c:8d} " + "  ".join(f"{k} {100*sum(L.distance(strict(r['target']),strict(v[r['id']])) for r in part)/c:.2f} %" for k,v in runs.items()))
print("table pages: class the reader gives (truth: Table)")
for k,v in runs.items():
    as_table=sum("<class_Table>" in v[r["id"]] for r in tab); print(f"  {k}: {as_table} of {len(tab)} read as a table;", "text pages read as table:", sum("<class_Table>" in v[r["id"]] for r in txt))
for r in tab:
    t=strict(r["target"]); print(f"  {r['id']:22s} {r['volume'][:28]:28s} chars {len(t):5d} before {L.distance(t,strict(runs['before'][r['id']])):4d} RL {L.distance(t,strict(runs['RL'][r['id']])):4d} edits; read as table: before {'<class_Table>' in runs['before'][r['id']]}, RL {'<class_Table>' in runs['RL'][r['id']]}")
