"""The reader's per-scan columns for E68's 3,651 calibration scans, aggregated exactly as page_checks_to_lance.py does for pool scans (CURATION F6).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 nice -n 10 /mnt/scratch/gabriel/envs/sdm/bin/python \\
        runs/htr/curate/prototypes/calibration_reader_columns.py /mnt/scratch/gabriel/htr/quality/calibration_reader

Input: the per-page disagreement kumo_calibration_read.sh wrote with read_disagreement.py
(runs/htr/curate/pool_read/kumo_cal_disagreement.parquet: id, label_chars, edits, finish) and the set's
pages.meta.jsonl (page id -> scan). Per scan, as page_checks_to_lance.py: ``pages_read`` (pages with a reading),
``read_disagreement`` (edits over label characters, the scan's pages together, only pages whose reading ended by
itself, finish == "stop"), ``read_looped`` (a read page did not end by itself; null where no page was read).
Scans not staged (209: no fold found, odd, print, ...) are absent from the set and keep nulls everywhere, as pool scans
of those kinds do in scans.lance. Writes OUT_DIR/columns.parquet keyed by ``scan`` (all 3,651 rows), never overwrites.
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

S = Path("/mnt/scratch/gabriel/htr"); READS = Path("runs/htr/curate/pool_read")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); target = out / "columns.parquet"
assert not target.exists(), f"{target} exists"

scan_of = {}
for line in open(S / "kumo_cal_nemotron/pages.meta.jsonl", encoding="utf-8").read().split("\n"):
    if line: meta = json.loads(line); scan_of[meta["id"]] = meta["scan"].rsplit(".", 1)[0]
read = pd.read_parquet(READS / "kumo_cal_disagreement.parquet")[["id", "label_chars", "edits", "finish"]]
pages = pd.DataFrame({"id": list(scan_of), "scan": list(scan_of.values())}).merge(read, on="id", how="left")
print(len(pages), "pages of", pages.scan.nunique(), "scans;", int(pages.finish.notna().sum()), "read;", pages.finish.value_counts().to_dict(), flush=True)
ended = pages.finish == "stop"; by = pages.groupby("scan")
scans = pd.DataFrame({
    "pages_read": by.finish.count().astype("int32"),
    "read_disagreement": (pages[ended].groupby("scan").edits.sum() / pages[ended].groupby("scan").label_chars.sum().clip(lower=1)).astype("float32"),
    "read_looped": pages.assign(looped=pages.finish.notna() & ~ended).groupby("scan").looped.any(),
}).reset_index()
scans["read_looped"] = scans.read_looped.astype(object).where(scans.pages_read > 0, None)  # no page read: not known
scans["pages_staged"] = scans.scan.map(by.size()).astype("int32")

cal = pd.read_parquet(S / "quality/calibration.parquet", columns=["scan", "bad", "cer_matched"])
table = cal[["scan"]].merge(scans, on="scan", how="left")
assert len(table) == len(cal) and table.scan.is_unique
table["pages_read"] = table.pages_read.astype("Int32"); table["pages_staged"] = table.pages_staged.astype("Int32"); table["read_looped"] = table.read_looped.astype("boolean")
table.to_parquet(target)

j = cal.merge(table, on="scan"); have = j.read_disagreement.notna()
print(f"calibration scans {len(j)}; staged {int(j.pages_staged.notna().sum())}; pages_read > 0 {int((j.pages_read > 0).sum())}; read_disagreement {int(have.sum())}; read_looped True {int(j.read_looped.fillna(False).sum())}")
q = j.read_disagreement[have].quantile([0.25, 0.5, 0.75, 0.9])
print("read_disagreement quartiles 25/50/75 %:", " / ".join(f"{v:.3f}" for v in q.iloc[:3]), f"| 90 %: {q.iloc[3]:.3f}")
print(f"on the {int(have.sum())} scans with a value: Spearman with cer_matched {spearmanr(j.read_disagreement[have], j.cer_matched[have]).statistic:.3f}; "
      f"AUC against bad {roc_auc_score(j.bad[have], j.read_disagreement[have]):.3f} (bad share {j.bad[have].mean():.1%}); bad share where not read {j.bad[~have].mean():.1%} of {int((~have).sum())}")
for lim in (0.1, 0.2, 0.3): print(f"  read_disagreement over {lim}: {int((j.read_disagreement > lim).sum())} scans, of them bad {j.bad[j.read_disagreement > lim].mean():.1%}")
print("written", target)
