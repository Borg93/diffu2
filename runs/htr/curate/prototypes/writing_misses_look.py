"""The pool scans the writing layer calls least covered, drawn to be looked at (CURATION E11, E61: "real misses
untested"): does a low ``covered`` mean writing the old labels miss?

    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 OMP_NUM_THREADS=4 uv run python runs/htr/curate/prototypes/writing_misses_look.py OUT_DIR

Handwritten running text of the pools, 16 scans drawn at random from each band of ``covered`` (under 0.3, 0.3 to 0.6,
0.6 to 0.8, and over 0.95 for comparison). On each scan: red where the layer sees writing outside the labels' closed
region, green where it sees writing inside it, the labels' region outlined in blue. On the CPU.
"""

import random
import sys
from pathlib import Path

import lance
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from diffu_curate.cli import _pool
from diffu_curate.settings import CurateSettings
from diffu_curate.writing import WritingLayer, _Scans, closed

BANDS = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.95, 1.01)]
EACH = 16


def main() -> None:
    out = Path(sys.argv[1])
    settings = CurateSettings()
    table = lance.dataset("runs/htr/curate/scans.lance")
    layer = WritingLayer(Path("runs/htr/curate/writing_tune/heads.pt"), "cpu")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    for low, high in BANDS:
        where = f"pool != 'gt' AND kind = 'handwritten_text' AND is_table = false AND lines > 5 AND covered >= {low} AND covered < {high}"
        rows = table.to_table(columns=["image", "pool", "scan", "covered", "filled"], filter=where).to_pylist()
        random.Random(0).shuffle(rows)
        pairs = [(row["image"], str(_pool(settings, row["pool"]).label_file(row["scan"]))) for row in rows[:EACH]]
        tiles = []
        for row, (_, pixels, mask) in zip(rows[:EACH], _Scans(pairs), strict=True):
            if pixels is None:
                continue
            writing = layer.writing(pixels[None])[0].numpy()
            region = closed(mask[None].bool())[0].numpy()
            picture = pixels.permute(1, 2, 0).numpy().astype(np.float32)
            big = lambda m: np.asarray(Image.fromarray(m).resize((picture.shape[1], picture.shape[0]), Image.Resampling.NEAREST))  # noqa: E731
            outside, inside, labelled = big(writing & ~region), big(writing & region), big(region)
            picture[outside] = picture[outside] * 0.45 + np.array([255, 0, 0]) * 0.55
            picture[inside] = picture[inside] * 0.7 + np.array([0, 170, 0]) * 0.3
            tile = Image.fromarray(picture.astype(np.uint8))
            tile.thumbnail((620, 620))
            framed = Image.new("RGB", (tile.width, tile.height + 26), "white")
            framed.paste(tile, (0, 26))
            ImageDraw.Draw(framed).text((3, 3), f"{row['scan']}  covered {row['covered']:.2f} filled {row['filled']:.2f}", fill="black", font=font)
            tiles.append(framed)
        width = max(t.width for t in tiles) * 4
        height = sum(max(t.height for t in tiles[k : k + 4]) for k in range(0, len(tiles), 4))
        sheet, y = Image.new("RGB", (width, height), "white"), 0
        for k in range(0, len(tiles), 4):
            for j, t in enumerate(tiles[k : k + 4]):
                sheet.paste(t, (j * width // 4, y))
            y += max(t.height for t in tiles[k : k + 4])
        sheet.save(out / f"covered_{low:.2f}_{min(high, 1.0):.2f}.jpg", quality=85)
        print(f"covered {low} to {high}: {len(rows):,} scans, {len(tiles)} drawn", flush=True)


if __name__ == "__main__":
    main()
