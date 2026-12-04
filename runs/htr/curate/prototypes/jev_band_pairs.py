"""The scans Jev scores next: the pool scans whose reading by our reader disagrees with the old label by LOW to HIGH
(CURATION E82; E79 found Jev's gain there and nowhere under 0.10), not scored yet, as the scorer's pairs.

    uv run python runs/htr/curate/prototypes/jev_band_pairs.py OUT_STEM [LOW HIGH]     (default 0.10 0.40)

Writes ``OUT_STEM.a.tsv`` and ``OUT_STEM.b.tsv`` (a scan's image and its ALTO file a line): the scans shuffled once
(seed 0), so those scored at any moment are a random sample of the band, and dealt to two files by turns, so two cards
can each take one. Read-only on scans.lance.
"""

import random
import sys
from pathlib import Path

import lance

from diffu_curate.settings import CurateSettings

out = Path(sys.argv[1])
low, high = (float(value) for value in sys.argv[2:4]) if len(sys.argv) > 3 else (0.10, 0.40)
settings = CurateSettings()
where = f"pool != 'gt' AND read_disagreement >= {low} AND read_disagreement <= {high} AND jev_page IS NULL"
rows = lance.dataset("runs/htr/curate/scans.lance").to_table(columns=["image", "pool", "scan"], filter=where).to_pylist()
rows.sort(key=lambda row: row["image"])
random.Random(0).shuffle(rows)
pairs, lost = [], 0
pools = {name: settings.pool(name) for name in {row["pool"] for row in rows}}
for row in rows:
    labels = pools[row["pool"]].label_file(row["scan"])
    if labels.is_file() and Path(row["image"]).is_file():
        pairs.append(f"{row['image']}\t{labels}\n")
    else:
        lost += 1
out.parent.mkdir(parents=True, exist_ok=True)
for name, part in (("a", pairs[0::2]), ("b", pairs[1::2])):
    Path(f"{out}.{name}.tsv").write_text("".join(part), encoding="utf-8")
print(f"{len(rows):,} scans from {low} to {high} without a Jev score; {lost:,} without their image or label file; "
      f"{len(pairs[0::2]):,} and {len(pairs[1::2]):,} pairs in {out}.a.tsv and {out}.b.tsv")
