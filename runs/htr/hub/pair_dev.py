"""Reads of the 974 dev pages compared page by page: is a serving change inside the run-to-run noise?

Two servers with the same settings do not give the same reads (batching changes the arithmetic), so a CER
difference between two settings means something only beside the difference between two runs of one setting.
For each pair of reads, on the 954 pages without tables and the 20 table pages apart: pages read identically,
pages better and worse against the truth, the CER difference with a 95 % interval from resampling pages, and
the pages that moved most.

    uv run --with rapidfuzz --with numpy python runs/htr/hub/pair_dev.py NAME=READS.jsonl NAME=READS.jsonl ...

Every pair of the names given is compared, in the order given (give the two base runs first: that pair is the noise).
"""
import itertools, json, re, sys
import numpy as np
from rapidfuzz.distance import Levenshtein as L
# the text rule of runs/htr/rlvr/dev_without_tables.py (a script without functions to import)
TABLE = re.compile(r"\\begin\{tabular\}\{[^}]*\}|\\end\{tabular\}|\\linebreak\{\}|\\\\| & "); LAYOUT = re.compile(r"<x_[^>]+><y_[^>]+>|<class_[^>]+>")
strict = lambda a: " ".join(TABLE.sub(" ", LAYOUT.sub("\n", a)).replace("#", " ").split())
rows = lambda p: [json.loads(l) for l in open(p).read().split("\n") if l.strip()]

def main():
    dev = rows("/mnt/scratch/gabriel/htr/rlvr/data_dev_all/monitor.jsonl")
    runs = {k: {r["id"]: r["raw"] for r in rows(p)} for k, p in (a.split("=", 1) for a in sys.argv[1:])}
    truth = {r["id"]: strict(r["target"]) for r in dev}
    edits = {k: {i: L.distance(truth[i], strict(v[i])) for i in truth} for k, v in runs.items()}
    rng = np.random.default_rng(0)
    for name, part in (("954 without tables", [r["id"] for r in dev if not r["has_table"]]), ("20 table pages", [r["id"] for r in dev if r["has_table"]])):
        chars = np.array([len(truth[i]) for i in part])
        print(f"== {name}: {chars.sum()} characters")
        for a, b in itertools.combinations(runs, 2):
            ea = np.array([edits[a][i] for i in part]); eb = np.array([edits[b][i] for i in part])
            same = sum(runs[a][i] == runs[b][i] for i in part)
            picks = rng.integers(0, len(part), (2000, len(part)))
            boot = 100 * ((eb - ea)[picks].sum(1) / chars[picks].sum(1))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            order = np.argsort(eb - ea); moved = [f"{part[j]} {int(eb[j] - ea[j]):+d}" for j in list(order[:2]) + list(order[-2:]) if eb[j] != ea[j]]
            print(f"  {a} -> {b}: CER {100 * ea.sum() / chars.sum():.2f} -> {100 * eb.sum() / chars.sum():.2f} % (change {100 * (eb - ea).sum() / chars.sum():+.2f}, 95 % {lo:+.2f} to {hi:+.2f}) | "
                  f"identical {same} of {len(part)}, better {int((eb < ea).sum())}, worse {int((eb > ea).sum())} | without the 4 largest moves {100 * (eb - ea)[order[2:-2]].sum() / chars.sum():+.3f} | {'; '.join(moved)}")

if __name__ == "__main__":
    main()
