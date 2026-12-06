"""The fold of every opening, placed at full resolution around the middle of the scan (CURATION E18, E31).

:func:`place` moves a cut, within a band around a first guess, onto the fold itself: the band is read at about 2,400
px of scan width; thin dark vertical detail is brought out (a closing along the row minus the image); a fold is dark
down the whole height where writing is dark in some rows only, so a column is scored by the detail it holds in most of
its rows (a low quantile down the column), the band sheared a little each way since a fold is seldom upright. Where
no column stands out the guess is kept. (E18 placed around the gutter network's answer; its scoring against the
labels is ``prototypes/cut_place.py``.)

Against 200 folds marked by hand, the placer searching 6 % of the width to either side of the middle finds a fold line
in 87 % of scans and is then off by more than 1 % of the width in 2 %. :func:`place_folds` runs it over every scan
the vision-language model calls an opening and that has no row yet, appending to folds.lance (image, fold_x,
fold_stands, fold_found) in batches; resumable. With ``pool``: over every pool scan with labelled lines that the
gutter network calls an opening (2.9 million; of the described scans the head would cut, 98.4 % are among such), in
an order shuffled once, so that the scans placed at any moment are a random sample of the pools.

    uv run diffu-curate columns folds [WORKERS] [--pool]
"""

from __future__ import annotations

import fcntl
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
WIDTH = 2400  # the scan's width the band is read at
BAND = 0.03  # the band reaches this share of the width to either side of the first guess (E18, around the network's)
THIN = 31  # px at WIDTH: dark detail narrower than this along a row is a line or a stroke
MOST = 0.35  # a fold is dark in all but this share of a column's rows
LEANS = (-0.02, -0.01, 0.0, 0.01, 0.02)  # the fold's lean tried, px across per px down
CLEAR = 4.0  # a fold's column stands this many times above the band's usual column
FOLD_BAND = 0.06  # the band around the middle of the scan that folds.lance's folds are searched in (E31)
BATCH = 2000  # scans placed between appends
ROW = pa.schema(
    [("image", pa.utf8()), ("fold_x", pa.float32()), ("fold_stands", pa.float32()), ("fold_found", pa.bool_())]
)
DESCRIBED = "vl_layout IN ('opening_both_pages_written', 'opening_one_page_empty')"
POOL = "pool != 'gt' AND lines > 0 AND gutter_score >= 0.5"


def place(image: str, x: float, band: float = BAND) -> tuple[float, float] | None:
    """The cut for the scan at ``image`` whose fold is first guessed at ``x`` (a share of the width), searched ``band``
    of the width to either side, and how far the fold found stands above the band's other columns (under
    :data:`CLEAR`: none found, the cut is ``x``); None for an unreadable scan."""
    try:
        with Image.open(image) as scan:
            scan.draft("L", (WIDTH, WIDTH * 4))
            grey = scan.convert("L")
    except (OSError, ValueError):
        return None
    k = WIDTH / grey.width
    if k < 1:
        grey = grey.resize((WIDTH, max(1, round(grey.height * k))), Image.Resampling.BILINEAR)
    w = grey.width
    left, right = max(0, round((x - band) * w)), min(w, round((x + band) * w))
    strip = np.asarray(grey.crop((left, 0, right, grey.height)), dtype=np.float32)
    strip = strip[strip.shape[0] // 8 : strip.shape[0] - strip.shape[0] // 8]  # a page's top and bottom edges differ
    thin = ndimage.grey_closing(strip, size=(1, THIN)) - strip
    rows = np.arange(len(thin)) - len(thin) / 2
    best = (0.0, x)
    for lean in LEANS:
        shift = np.round(lean * rows).astype(int)
        sheared = np.stack([np.roll(row, -move) for row, move in zip(thin, shift, strict=True)])
        column = np.quantile(sheared, MOST, axis=0)
        column[: THIN // 2] = 0
        column[-(THIN // 2) :] = 0
        at = int(np.argmax(column))
        stands = float(column[at] / (np.median(column) + 2.0))
        if stands > best[0]:
            best = (stands, (left + at) / w)
    return (best[1], best[0]) if best[0] >= CLEAR else (x, best[0])


def place_folds(home: Path, workers: int = 16, pool: bool = False) -> None:
    """Place the fold of every opening of ``home/scans.lance`` not yet in ``home/folds.lance``, appending to it.

    One placer at a time (``home/folds.lock``): a second would place the same scans again, so it does nothing.
    """
    out = home / "folds.lance"
    lock = (home / "folds.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another placer is running: nothing done", flush=True)
        return
    openings = (
        lance.dataset(str(home / "scans.lance"))
        .to_table(columns=["image"], filter=POOL if pool else DESCRIBED)
        .column("image")
        .to_pylist()
    )
    if pool:
        random.Random(0).shuffle(openings)
    done = (
        set(lance.dataset(str(out)).to_table(columns=["image"]).column("image").to_pylist()) if out.exists() else set()
    )
    todo = [image for image in openings if image not in done]
    print(len(openings), "openings,", len(todo), "to place", flush=True)
    around_middle = partial(place, x=0.5, band=FOLD_BAND)
    with ProcessPoolExecutor(workers) as placers:
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            found = list(placers.map(around_middle, batch, chunksize=8))
            rows = [(image, *got) for image, got in zip(batch, found, strict=True) if got is not None]
            table = pa.table(
                {
                    "image": [r[0] for r in rows],
                    "fold_x": [r[1] for r in rows],
                    "fold_stands": [r[2] for r in rows],
                    "fold_found": [r[2] >= CLEAR for r in rows],
                },
                schema=ROW,
            )
            lance.write_dataset(table, str(out), mode="append" if out.exists() else "create")
            print(start + len(batch), "of", len(todo), flush=True)
    lance.dataset(str(out)).optimize.compact_files()
    print("done", flush=True)
