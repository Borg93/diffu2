"""KumoTabular's second scoring (with the reader's columns) as columns of scans.lance (CURATION E68, E80).

    flock runs/htr/curate/scans.lock uv run python runs/htr/curate/prototypes/quality_v2_to_lance.py [SCORES]

``SCORES`` (``/mnt/scratch/gabriel/htr/quality/scores_v2``, by ``quality_score_v2.py``) holds a row a scan that has a
reading: ``quality_bad`` and ``quality_cer``. They take the place of the first scoring's values in the columns of the
same names; a scan without a reading keeps the first scoring's value, so ``read_disagreement IS NOT NULL`` says which
scoring a row holds. The table's version is tagged first (``before-quality-v2-DATE``), and the first scoring's values
of the scans named are written beside the scores (``SCORES/../v1_vs_v2.parquet``: image, the two scorings) for the
comparison. Run again after a later scoring: it reads the parts as they stand, and keeps a comparison that is there.
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
import sys
from datetime import date
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq

from diffu_curate.table import add_features

SCANS = Path("runs/htr/curate/scans.lance")
COLUMNS = ("quality_bad", "quality_cer")
SAMPLE = 5


def main() -> None:
    scores = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/scratch/gabriel/htr/quality/scores_v2")
    parts = sorted(scores.glob("part-*.parquet"))
    features = pa.concat_tables([pq.read_table(part, columns=["image", *COLUMNS]) for part in parts])
    features = features.set_column(0, "image", features["image"].cast(pa.utf8()))
    table = lance.dataset(str(SCANS))
    before = table.version
    tag = f"before-quality-v2-{date.today():%d%b}".lower()
    if tag not in table.tags.list():
        table.tags.create(tag, before)
    sample = features["image"].slice(0, SAMPLE).to_pylist()
    where = "image IN (" + ", ".join("'" + image.replace("'", "''") + "'" for image in sample) + ")"
    shown = ["image", *COLUMNS, "read_disagreement"]
    print(f"{len(parts)} parts, {features.num_rows:,} scans; version {before} tagged {tag}")
    print(table.to_table(columns=shown, filter=where).to_pandas().to_string())
    beside = scores.parent / "v1_vs_v2.parquet"
    if not beside.exists():
        first = table.to_table(columns=["image", *COLUMNS], filter="read_disagreement IS NOT NULL")
        first = first.rename_columns(["image", *(f"{name}_v1" for name in COLUMNS)])
        first = first.set_column(0, "image", first["image"].cast(pa.utf8()))
        pq.write_table(first.join(features, "image", join_type="inner"), beside)
        print(f"the first scoring's values beside the second's: {beside}")
    matched = add_features(SCANS, features)
    table = lance.dataset(str(SCANS))
    print(f"{matched:,} of {features.num_rows:,} scored scans given the second scoring; version {before} -> {table.version}")
    print(table.to_table(columns=shown, filter=where).to_pandas().to_string())


if __name__ == "__main__":
    main()
