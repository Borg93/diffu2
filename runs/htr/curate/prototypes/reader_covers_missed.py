"""Does the reader box the writing the old pipeline left without a label? (CURATION E90)

A sample of built pool pages by band of ``page_covered`` (the share of a page's writing inside the old labels). On
each page the writing layer is set against the reader's own block boxes and, in the same frame, against the old
label's block boxes. A page the old pipeline labelled in part is usable with the reader's text if the reader's boxes
hold the writing the old ones leave out.

    PYTHONPATH=runs/htr/curate/prototypes OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES="" NUMPY_MADVISE_HUGEPAGE=0 \
        ARROW_DEFAULT_MEMORY_POOL=system uv run python runs/htr/curate/prototypes/reader_covers_missed.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import lance
import numpy as np
import pandas as pd
import torch
from PIL import Image
from reader_quality_writing import HEADS, box_mask

from diffu_curate.writing import LONG, MASK_STEP, WritingLayer, _shares, fitted_size

PAGES = "runs/htr/curate/train_pages.lance"
READS = Path("runs/htr/curate/pool_read")
BASE = (
    "is_table = false AND table_p < 0.1 AND kind IN ('handwritten_text', 'handwritten_table_or_ledger') "
    "AND page_turn = 0 AND read_looped = false AND read_nemotron IS NOT NULL AND set != 'trusted_v1'"
)
BANDS = {"under 0.6": "page_covered < 0.6", "0.6 to 0.9": "page_covered >= 0.6 AND page_covered < 0.9"} | {
    "0.9 and over": "page_covered >= 0.9"
}
EACH = 200
SEED = 7
COLUMNS = ["page", "set", "volume", "page_image", "target", "label_chars", "read_chars", "page_covered"]
COLUMNS += ["read_disagreement", "quality_bad"]


def sample() -> pd.DataFrame:
    """``EACH`` pages a band, at random."""
    pages = lance.dataset(PAGES)
    drawn = []
    for band, rule in BANDS.items():
        held = pages.to_table(columns=COLUMNS, filter=f"{BASE} AND {rule}").to_pandas()
        drawn.append(held.sample(EACH, random_state=SEED).assign(band=band, held=len(held)))
    return pd.concat(drawn, ignore_index=True)


def raw_answers(pages: pd.DataFrame) -> dict[str, str]:
    """The reader's whole answers, boxes and all, from the pool read's files."""
    wanted = {name: set(part.page) for name, part in pages.groupby("set")}
    found = {}
    for name, ids in wanted.items():
        with (READS / f"{name}_vllm.jsonl").open(encoding="utf-8") as lines:
            for line in lines:
                if line[8:28].split('"', 1)[0] in ids:
                    row = json.loads(line)
                    found[row["id"]] = row["raw"]
                    if len(found.keys() & ids) == len(ids):
                        break
    return found


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    pages = sample()
    raw = raw_answers(pages)
    pages = pages[pages.page.isin(raw)].reset_index(drop=True)
    layer = WritingLayer(HEADS, "cpu")
    found = []
    for count, row in enumerate(pages.itertuples()):
        with Image.open(row.page_image) as scan:
            scan.draft("RGB", (LONG * 2, LONG * 2))
            size = fitted_size(*scan.size)
            fitted = scan.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        writing = layer.writing(torch.from_numpy(np.asarray(fitted)).permute(2, 0, 1)[None])
        small = (size[0] // MASK_STEP, size[1] // MASK_STEP)
        reader = _shares(writing, box_mask(raw[row.page], small)[None])[0]
        old = _shares(writing, box_mask(row.target, small)[None])[0]
        found.append(
            {
                "page": row.page,
                "written": reader.written,
                "reader_covered": reader.covered,
                "reader_boxed": reader.labelled,
                "reader_filled": reader.filled,
                "old_covered": old.covered,
                "old_boxed": old.labelled,
                "raw": raw[row.page],
            }
        )
        if count % 50 == 0:
            print(count, {k: v for k, v in found[-1].items() if k != "raw"}, flush=True)
    pages.merge(pd.DataFrame(found), on="page").to_parquet(out / "pages.parquet")
    print(f"written {out / 'pages.parquet'}: {len(found)} pages")


if __name__ == "__main__":
    main()
