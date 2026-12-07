"""The writing layer against the reader's own boxes, as features for the reader's quality model (CURATION E89).

``diffu-curate writing`` compares where a scan holds writing with where the old labels say lines are. Here the labels
are the reader's: the boxes of the blocks in its answer. Writing outside every box is a page read in part; boxes over
no writing are text placed where there is none. No old label and no truth is needed, so the same numbers exist for any
page the reader reads. As a check of the frame the truth's boxes are scored the same way (``truth_covered``: near 1
if the boxes and the image share one frame); that column is not a feature.

    OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES="" NUMPY_MADVISE_HUGEPAGE=0 uv run python \
        runs/htr/curate/prototypes/reader_quality_writing.py TABLE.parquet OUT.parquet
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from diffu_curate.writing import LONG, MASK_STEP, WritingLayer, _shares, fitted_size

HEADS = Path("runs/htr/curate/writing_tune/heads.pt")
BOX = re.compile(r"<x_([0-9.]+)><y_([0-9.]+)>.*?<x_([0-9.]+)><y_([0-9.]+)><class_[A-Za-z-]+>", re.S)
READS = {
    "dev": Path("/mnt/scratch/gabriel/htr/rlvr/eval/sft_dev974/reads/hf_norepeat10.monitor.jsonl"),
    "test": Path("runs/htr/nemotron_parse/test_read_foldcut_selftrain/pages.jsonl"),
}
TRUTHS = {
    "dev": Path("/mnt/scratch/gabriel/htr/rlvr/data_dev_all/monitor.jsonl"),
    "test": Path("data/htr/nemotron_parse_pages_foldcut200.test.jsonl"),
}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def box_mask(answer: str, size: tuple[int, int]) -> torch.Tensor:
    """The answer's block boxes (shares of the page) as a mask of ``size`` (width, height)."""
    mask = np.zeros((size[1], size[0]), dtype=bool)
    for left, top, right, bottom in BOX.findall(answer):
        x0, x1 = sorted((round(float(left) * size[0]), round(float(right) * size[0])))
        y0, y1 = sorted((round(float(top) * size[1]), round(float(bottom) * size[1])))
        mask[max(0, y0) : y1 + 1, max(0, x0) : x1 + 1] = True
    return torch.from_numpy(mask)


def main() -> None:
    table, out = pd.read_parquet(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise FileExistsError(f"{out} exists: give a new file")
    raw = {row["id"]: row["raw"] for path in READS.values() for row in rows(path)}
    truth = {row["id"]: row["target"] for row in rows(TRUTHS["dev"])}
    truth |= {Path(row["images"][0]).stem: row["messages"][1]["content"] for row in rows(TRUTHS["test"])}
    layer = WritingLayer(HEADS, "cpu")
    found = []
    for count, (page, image) in enumerate(zip(table.page, table.image, strict=True)):
        with Image.open(image) as scan:
            scan.draft("RGB", (LONG * 2, LONG * 2))
            size = fitted_size(*scan.size)
            fitted = scan.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        writing = layer.writing(torch.from_numpy(np.asarray(fitted)).permute(2, 0, 1)[None])
        small = (size[0] // MASK_STEP, size[1] // MASK_STEP)
        read = _shares(writing, box_mask(raw[page], small)[None])[0]
        true = _shares(writing, box_mask(truth[page], small)[None])[0]
        found.append(
            {
                "page": page,
                "written": read.written,
                "boxed": read.labelled,
                "written_in_boxes": read.covered,
                "boxes_filled": read.filled,
                "written_outside": read.written * (1 - read.covered),
                "truth_covered": true.covered,
            }
        )
        if count % 100 == 0:
            print(count, found[-1], flush=True)
    pd.DataFrame(found).to_parquet(out)
    print(f"written {out}: {len(found)} pages")


if __name__ == "__main__":
    main()
