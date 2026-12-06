"""The hand marks, the placed folds and the map's clusters as columns of scans.lance (CURATION E30).

mark (cut, no_cut, single, not_a_page, odd: :func:`hand_marks`, the fold clicks over the bulk marks), mark_fold_x (a
clicked fold), fold_x and fold_found (folds.lance, by ``diffu-curate columns folds``), cluster, map_x, map_y
(scan_map.lance). Run again after new marks or folds: columns that exist are updated in place.

    flock runs/htr/curate/scans.lock uv run diffu-curate columns marks
"""

from __future__ import annotations

from pathlib import Path

import lance
import pandas as pd
import pyarrow as pa

from diffu_curate.table import add_features


def latest(table: Path) -> pd.Series:
    """The mark of each image in the marks table at ``table``, its latest row winning."""
    rows = lance.dataset(str(table)).to_table(columns=["image", "mark", "marked_at"]).to_pandas()
    return rows.sort_values("marked_at").drop_duplicates("image", keep="last").set_index("image").mark


def hand_marks(home: Path) -> pd.Series:
    """Every scan marked by hand and its class (cut, no_cut, single, not_a_page, odd), by image.

    Marks: fold_marks (one scan at a time; a clicked fold is "cut"), then cut_marks (gallery) and region_marks (map),
    the latest row of an image winning within a table and the fold marks over the others; "unsure" is left out.
    """
    bulk = pd.concat([latest(home / "cut_marks.lance"), latest(home / "region_marks.lance")])
    bulk = bulk[~bulk.index.duplicated(keep="last")]
    single = latest(home / "fold_marks.lance").replace({"fold": "cut"})
    single = single[single != "unsure"]
    return pd.concat([bulk[~bulk.index.isin(single.index)], single])


def join_marks(home: Path) -> None:
    """Join the marks, the clicked folds, the placed folds and the map's places to ``home/scans.lance``."""
    scans = home / "scans.lance"
    mark = hand_marks(home)
    print(add_features(scans, pa.table({"image": mark.index.tolist(), "mark": mark.tolist()})), "marks")
    clicks = (
        lance.dataset(str(home / "fold_marks.lance"))
        .to_table()
        .to_pandas()
        .sort_values("marked_at")
        .drop_duplicates("image", keep="last")
    )
    clicks = clicks[clicks.mark == "fold"]
    clicked = pa.table(
        {"image": clicks.image.tolist(), "mark_fold_x": clicks.x.astype("float32").tolist()},
        schema=pa.schema([("image", pa.utf8()), ("mark_fold_x", pa.float32())]),
    )
    print(add_features(scans, clicked), "clicked folds")
    folds = (
        lance.dataset(str(home / "folds.lance"))
        .to_table(columns=["image", "fold_x", "fold_found"])
        .to_pandas()
        .drop_duplicates("image", keep="last")
    )
    placed = pa.table(
        {
            "image": pa.array(folds.image, pa.utf8()),
            "fold_x": pa.array(folds.fold_x, pa.float32()),
            "fold_found": pa.array(folds.fold_found, pa.bool_()),
        }
    )
    print(add_features(scans, placed), "folds")
    spot = lance.dataset(str(home / "scan_map.lance")).to_table().to_pandas().drop_duplicates("image", keep="last")
    mapped = pa.table(
        {
            "image": pa.array(spot.image, pa.utf8()),
            "map_x": pa.array(spot.map_x, pa.float32()),
            "map_y": pa.array(spot.map_y, pa.float32()),
            "cluster": pa.array(spot.cluster, pa.int32()),
        }
    )
    print(add_features(scans, mapped), "map places")
