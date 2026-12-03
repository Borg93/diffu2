"""Kumo's 3,651 calibration scans (CURATION E68, F6) staged for the set builder, as stage_pool.py stages a pool.

The calibration scans are pool scans whose volumes the ground truth also holds, so no pool set holds them (stage_pool.py
takes only volumes without a ground-truth scan) and the pool read never read them. The list is
``/mnt/scratch/gabriel/htr/quality/calibration.parquet`` (scan, volume, pool). Each is staged as stage_pool.py's
``stage`` does (per volume an ``alto/`` folder of links to the old pipeline's label file, and a link to the scan), so
the set built from it carries the OLD label as each page's target, as the pool sets do: the reader's disagreement with
it is then measured exactly as for the pool scans (read_disagreement.py).

Which scans are read, by the pools' own cut rule: a scan the head calls an opening to cut (``cut_class`` "cut") and
whose fold line is found (folds.lance ``fold_found``) is cut there into two pages (``cuts.json``); a scan it calls a
single page is read whole. The rest (no fold found, ``no_cut``, ``odd``, ``print``, ``not_a_page``, no class: 209 of
3,651 on 3 Dec) are not read: an uncut opening is not a page the reader was trained on. Tables and printed scans that
pass the cut rule are read too (the pools leave them out by kind; the join can do the same).

    NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system CUDA_VISIBLE_DEVICES="" \\
        uv run python runs/htr/kumo_calibration_stage.py OUT [LIMIT]

Writes ``OUT/<volume>/...`` links, ``OUT/cuts.json`` and ``OUT/scans.parquet`` (the scans staged with their columns
and ``read_as``: cut, single). LIMIT stages only the first so many (a check). Reads scans.lance and folds.lance, writes
to neither.
"""
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "curate" / "prototypes"))
from stage_pool import COLUMNS, HOME, stage  # noqa: E402  (the pools' own staging of one scan)

from diffu_curate.settings import CurateSettings  # noqa: E402

CALIBRATION = Path("/mnt/scratch/gabriel/htr/quality/calibration.parquet")


def calibration_scans() -> pd.DataFrame:
    """The calibration scans' rows of scans.lance with their fold, and how each is read (cut, single or None)."""
    wanted = pd.read_parquet(CALIBRATION, columns=["scan", "volume", "pool"])
    keys = set(zip(wanted.volume.astype(str), wanted.scan))
    volumes = ",".join(f"'{v}'" for v in sorted({v for v, _ in keys}))
    scans = lance.dataset(str(HOME / "scans.lance")).to_table(columns=COLUMNS, filter=f"volume IN ({volumes})").to_pandas()
    scans = scans[[(v, s) in keys for v, s in zip(scans.volume.astype(str), scans.scan)]]
    folds = lance.dataset(str(HOME / "folds.lance")).to_table(columns=["image", "fold_x", "fold_found"]).to_pandas()
    scans = scans.merge(folds.drop_duplicates("image", keep="last"), on="image", how="left")
    assert len(scans) == len(wanted), f"{len(scans)} of {len(wanted)} calibration scans found in scans.lance"
    assert scans.scan.is_unique  # cuts.json names a scan by its file stem
    cut = (scans.cut_class == "cut") & (scans.fold_found == True)  # noqa: E712 (a column with nulls)
    scans["read_as"] = None
    scans.loc[cut, "read_as"] = "cut"
    scans.loc[scans.cut_class == "single", "read_as"] = "single"
    return scans


if __name__ == "__main__":
    out = Path(sys.argv[1]); limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    scans = calibration_scans()
    print(len(scans), "calibration scans;", scans.read_as.value_counts(dropna=False).to_dict(),
          "| not read, by class:", scans[scans.read_as.isna()].cut_class.value_counts(dropna=False).to_dict())
    taken = scans[scans.read_as.notna()]
    taken = taken.head(limit) if limit else taken
    settings = CurateSettings()
    with ThreadPoolExecutor(32) as threads:
        staged = list(threads.map(lambda row: stage(out, row, settings), taken.itertuples()))
    taken = taken[staged]
    cuts = {row.scan: float(row.fold_x) for row in taken.itertuples() if row.read_as == "cut"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "cuts.json").write_text(json.dumps(cuts), encoding="utf-8"); taken.to_parquet(out / "scans.parquet")
    print(len(taken), "scans staged in", out, "|", len(cuts), "to cut |", taken.pool.value_counts().to_dict())
