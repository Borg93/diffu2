"""The five readers on the 200 test pages, page by page (CURATION E76, 6 Dec: why the fine-tunes did not beat
self-training's): the set summed up several ways, the kinds of edits, every pair with its interval, the differences
without the pages that moved most, by pool and by volume.

    uv run --with rapidfuzz python runs/htr/curate/prototypes/finetune_readers_compared.py OUT.pkl
"""
import json, sys, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
from diffu_curate.settings import CurateSettings, volume_of

READS = Path("runs/htr/nemotron_parse")
RUNS = {"none": "test_read_norepeat10", "oldlabels": "test_read_trusted_norepeat10", "selftrain": "test_read_selftrain2_norepeat10",
        "E76": "test_read_trusted2_norepeat10", "E77": "test_read_selftrain_nvidia_norepeat10"}
def rows(folder):
    out = []
    for line in open(READS / folder / "pages.jsonl", encoding="utf-8").read().split("\n"):
        if not line.strip(): continue
        p = json.loads(line); t, r = (unicodedata.normalize("NFC", p[k]).strip() for k in ("text", "prediction"))
        ops = Counter(op.tag for op in Levenshtein.editops(t, r))
        tw, rw = Counter(t.split()), Counter(r.split()); missing = sum((tw - rw).values()); extra = sum((rw - tw).values())
        out.append({"id": p["id"], "edits": Levenshtein.distance(t, r), "chars": len(t), "read_chars": len(r), "ins": ops["insert"], "dele": ops["delete"], "sub": ops["replace"],
                    "word_edits": Levenshtein.distance(t.split(), r.split()), "words": len(t.split()), "bag": max(missing, extra), "tokens": p.get("tokens")})
    return pd.DataFrame(out).set_index("id")
runs = {n: rows(f) for n, f in RUNS.items()}; ids = runs["none"].index; runs = {n: r.loc[ids] for n, r in runs.items()}
meta = {json.loads(l)["id"]: json.loads(l) for l in open("data/htr/nemotron_parse_pages.test.meta.jsonl", encoding="utf-8").read().split("\n") if l.strip()}
settings = CurateSettings()
pool = pd.Series({p: next((n for n, q in settings.pools.items() if (q.labels / volume_of(Path(meta[p]["scan"]).stem)).is_dir()), "in no pool") for p in ids})
kind = pd.read_json("runs/htr/curate/e22_rows.json").drop_duplicates("id").set_index("id").writing.reindex(ids)
vol = pd.Series({p: volume_of(Path(meta[p]["scan"]).stem) for p in ids})
print("pages", len(ids), "volumes", vol.nunique(), "| in a pool:", int((pool != "in no pool").sum()), "| tables:", int((kind == "table").sum()))
print("\n== A. the whole set, several ways to sum it up (%)")
t = {}
for n, r in runs.items():
    cer = 100 * r.edits / r.chars.clip(lower=1); text = kind != "table"
    top5 = r.edits.sort_values().tail(5).sum()
    t[n] = {"pooled CER": 100 * r.edits.sum() / r.chars.sum(), "mean of pages": cer.mean(), "median page": cer.median(), "pages under 5 %": int((cer < 5).sum()),
            "pages over 20 %": int((cer > 20).sum()), "share of edits in worst 5 pages": 100 * top5 / r.edits.sum(), "pooled, running text": 100 * r.edits[text].sum() / r.chars[text].sum(),
            "pooled, tables": 100 * r.edits[~text].sum() / r.chars[~text].sum()}
print(pd.DataFrame(t).round(2).to_string())
print("\n== B. what kind of edits (per 100 true characters): missed text, extra text, wrong letters; and reading length")
t = {n: {"missed (deletions)": 100 * r.dele.sum() / r.chars.sum(), "extra (insertions)": 100 * r.ins.sum() / r.chars.sum(), "wrong (substitutions)": 100 * r["sub"].sum() / r.chars.sum(),
         "read chars / true chars": r.read_chars.sum() / r.chars.sum(), "WER": 100 * r.word_edits.sum() / r.words.sum(), "word error ignoring order": 100 * r.bag.sum() / r.words.sum()} for n, r in runs.items()}
d = pd.DataFrame(t); d.loc["WER due to order"] = d.loc["WER"] - d.loc["word error ignoring order"]; print(d.round(2).to_string())
print("\n== C. every pair: pooled CER difference, row minus column (points; * = 95 % interval excludes 0), pages bootstrapped")
rng = np.random.default_rng(0); draws = rng.integers(0, len(ids), (10000, len(ids))); names = list(runs); m = pd.DataFrame("", index=names, columns=names)
for a in names:
    for b in names:
        if a == b: continue
        ea, eb, c = runs[a].edits.to_numpy(), runs[b].edits.to_numpy(), runs[a].chars.to_numpy()
        g = 100 * (ea[draws].sum(1) - eb[draws].sum(1)) / c[draws].sum(1); lo, hi = np.percentile(g, [2.5, 97.5])
        m.loc[a, b] = f"{100 * (ea.sum() - eb.sum()) / c.sum():+.2f}{'*' if lo > 0 or hi < 0 else ' '}"
print(m.to_string())
print("\n== D. the same differences against selftrain, robust: without the k pages that moved most (either way), and the median page")
for n in ("none", "oldlabels", "E76", "E77"):
    diff = runs[n].edits - runs["selftrain"].edits; order = diff.abs().sort_values(ascending=False).index; line = []
    for k in (0, 2, 5, 10):
        keep = order[k:]; line.append(f"without {k}: {100 * diff[keep].sum() / runs[n].chars[keep].sum():+.2f}")
    pc = 100 * runs[n].edits / runs[n].chars.clip(lower=1) - 100 * runs["selftrain"].edits / runs["selftrain"].chars.clip(lower=1)
    print(f"{n:10s} " + "; ".join(line) + f"; median page {pc.median():+.2f}; better on {(diff < 0).sum()}, worse on {(diff > 0).sum()}; the 5 pages that moved most carry {100 * diff[order[:5]].sum() / max(diff.sum(), 1e-9):.0f} % of the net difference")
print("\n== E. by where the page's volume is (pooled CER %)")
print(pd.DataFrame({n: r.groupby(pool.to_numpy()).apply(lambda x: 100 * x.edits.sum() / x.chars.sum()) for n, r in runs.items()}).round(2).assign(pages=pool.value_counts()).to_string())
print("\n== F. volume by volume: how many volumes each reader is best on, and the spread between volumes")
pv = pd.DataFrame({n: r.groupby(vol.to_numpy()).apply(lambda x: 100 * x.edits.sum() / x.chars.sum()) for n, r in runs.items()})
print("volumes:", len(pv), "| best reader counts:", pv.idxmin(axis=1).value_counts().to_dict()); print("spread of a volume's CER (selftrain): quartiles", pv.selftrain.quantile([.25, .5, .75]).round(2).tolist(), "max", round(pv.selftrain.max(), 1))
pd.concat({n: r for n, r in runs.items()}, axis=1).assign(pool=pool, kind=kind, volume=vol).to_pickle(sys.argv[1])
