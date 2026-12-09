"""What the page-level checks say, gathered per scan as columns of scans.lance (CURATION E58, E59).

    flock runs/htr/curate/scans.lock uv run --with rapidfuzz diffu-curate columns page-checks

For every scan whose pages are in a built set (trusted_v1, pool_v2 to pool_v5; the orientation network has seen all
of them, the reader those with a file in pool_read, pool_v3 as far as its read has come): `pages_read`,
`read_disagreement` (the reader's edits against the old label over the label's characters, the scan's pages together;
pages stopped as loops left out), `read_looped` (a page of it stopped as a loop), `turned` (a page of it called turned
with a probability over 0.9). Run again as the read goes on: it reads the reads' files as they stand.

A set's reading is scored by ``prototypes/read_disagreement.py``, run with this process's interpreter, which must hold
rapidfuzz (hence ``uv run --with rapidfuzz``).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import lance
import pandas as pd
import pyarrow as pa

from diffu_curate.table import add_features

SETS = ("trusted_v1", "pool_v2", "pool_v3", "pool_v4", "pool_v5")
BUILT = Path("/mnt/scratch/gabriel/htr")  # where the sets are built: <set>_nemotron/pages.meta.jsonl
TURNED = 0.9  # the network's probability over which a page is called turned


def _set_pages(home: Path, built: Path, name: str) -> pd.DataFrame:
    """A row a page of the set ``name``: its scan, its reading's edits and finish if read, its turn."""
    # the reading of the newer reader (selftrain2, test CER 6.63 %) where there is one: trusted_v1 and pool_v2 were
    # first read by nemotron-parse-more (7.55 %) and read again 7 to 9 Dec (pool_v2_reread.sh), so every set's
    # disagreement is the same reader's
    newer = home / f"pool_read/{name}_selftrain2_vllm.jsonl"
    reading = newer if newer.exists() else home / f"pool_read/{name}_vllm.jsonl"
    scored = home / f"disagreement/{name}{'_selftrain2' if newer.exists() else ''}.parquet"
    was_read = reading.exists()
    if was_read:
        script = home / "prototypes/read_disagreement.py"
        subprocess.run([sys.executable, str(script), str(reading), str(scored)], check=True, capture_output=True)
    scan_of = {}
    with open(built / f"{name}_nemotron/pages.meta.jsonl", encoding="utf-8") as lines:
        for line in lines:
            meta = json.loads(line)
            scan_of[meta["id"]] = meta["scan"].rsplit(".", 1)[0]
    if was_read:
        read = pd.read_parquet(scored)[["id", "label_chars", "edits", "finish"]]
    else:
        read = pd.DataFrame(
            {
                "id": pd.Series(dtype=str),
                "label_chars": pd.Series(dtype="int64"),
                "edits": pd.Series(dtype="int64"),
                "finish": pd.Series(dtype=object),
            }
        )
    turn = pd.read_parquet(home / f"orientation/{name}.parquet")[["id", "turn", "p"]]
    pages = pd.DataFrame({"id": list(scan_of), "scan": list(scan_of.values())})
    return pages.merge(read, on="id", how="left").merge(turn, on="id", how="left")


def join_page_checks(home: Path, built: Path = BUILT) -> None:
    """Gather the page checks of every set of :data:`SETS` per scan and join them to ``home/scans.lance``."""
    parts = []
    for name in SETS:
        pages = _set_pages(home, built, name)
        parts.append(pages)
        print(name, len(pages), "pages;", int(pages.finish.notna().sum()), "read", flush=True)
    pages = pd.concat(parts).drop_duplicates("id")
    ended = pages.finish == "stop"
    by = pages.groupby("scan")
    stopped = pages[ended].groupby("scan")
    scans = pd.DataFrame(
        {
            "pages_read": by.finish.count().astype("int32"),
            "read_disagreement": (stopped.edits.sum() / stopped.label_chars.sum().clip(lower=1)).astype("float32"),
            "read_looped": pages.assign(looped=pages.finish.notna() & ~ended).groupby("scan").looped.any(),
            "turned": pages.assign(turned=(pages.turn != 0) & (pages.p > TURNED) & pages.turn.notna())
            .groupby("scan")
            .turned.any(),
        }
    ).reset_index()
    scans["read_looped"] = scans.read_looped.astype(object).where(scans.pages_read > 0, None)  # no page read: not known
    image_of = (
        lance.dataset(str(home / "scans.lance"))
        .to_table(columns=["image", "scan"], filter="pool != 'gt'")
        .to_pandas()
        .set_index("scan")
        .image
    )
    scans["image"] = scans.scan.map(image_of)
    scans = scans[scans.image.notna()]
    features = pa.table(
        {
            "image": pa.array(scans.image, pa.utf8()),
            "pages_read": pa.array(scans.pages_read, pa.int32()),
            "read_disagreement": pa.array(scans.read_disagreement, pa.float32(), from_pandas=True),
            "read_looped": pa.array(scans.read_looped, pa.bool_(), from_pandas=True),
            "turned": pa.array(scans.turned.astype(bool), pa.bool_()),
        }
    )
    print(
        f"{add_features(home / 'scans.lance', features):,} scans given the page checks;",
        "read:",
        int((scans.pages_read > 0).sum()),
        "| looped:",
        int(scans.read_looped.fillna(False).sum()),
        "| turned:",
        int(scans.turned.sum()),
        f"| disagreement median {scans.read_disagreement.median():.3f}",
    )
