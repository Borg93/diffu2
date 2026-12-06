"""The DINOv3 and TIPSv2 vectors of every embedded scan as columns of scans.lance (CURATION E40; a column asked for).

    flock runs/htr/curate/scans.lock uv run diffu-curate columns vectors

From the parts of ``diffu-curate columns embed`` (the pools, the ground truth): `dinov3` and `tipsv2`, each 2,048
16-bit numbers (the class token and the mean patch token, each of unit length), about 13 GB a column. Run alone on the
table; it is tagged first.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq

from diffu_curate.table import add_features

PARTS = (Path("/mnt/scratch/gabriel/htr/embed_pool"), Path("/mnt/scratch/gabriel/htr/embed_gt"))  # the pools, the GT
TAG = "before-vectors"


def join_vectors(scans: Path, folders: Sequence[Path] = PARTS) -> None:
    """Join the vectors of the parts in ``folders`` to the table at ``scans``, its version tagged :data:`TAG` first.

    Raises:
        ValueError: If the table holds the vectors already.
    """
    start = time.time()
    held = lance.dataset(str(scans))
    if "dinov3" in held.schema.names:
        raise ValueError("the table holds the vectors already")
    if TAG not in held.tags.list():
        held.tags.create(TAG, held.version)
    parts = sorted(part for folder in folders for part in folder.glob("part-*.parquet"))
    features = pa.concat_tables([pq.read_table(part, columns=["image", "dinov3", "tipsv2"]) for part in parts])
    print(
        f"{len(features):,} scans from {len(parts)} parts read in {time.time() - start:.0f} s, "
        f"{features.nbytes / 1e9:.1f} GB; joining",
        flush=True,
    )
    joining = time.time()
    print(f"{add_features(scans, features):,} matched; joined in {time.time() - joining:.0f} s", flush=True)
    held = lance.dataset(str(scans))
    print(
        "version",
        held.version,
        held.schema.field("dinov3").type,
        "| rows with dinov3:",
        held.count_rows("dinov3 IS NOT NULL"),
        flush=True,
    )
