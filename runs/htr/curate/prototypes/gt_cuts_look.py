"""A sample of the GT's openings whose cut lies far from the fold, drawn to be looked at (CURATION E85).

    uv run python runs/htr/curate/prototypes/gt_cuts_look.py GT_CUTS.jsonl OUT_DIR

From ``gt_cuts_counted.py``'s lines: eight scans at random from each band of the distance between the cut the labelled
lines give and the fold found (3 to 5 %, 5 to 8 %, over 8 % of the scan's width), no line across the fold. Red: the
cut the training pages were made with. Blue: the fold found. Green: the labelled lines' boxes.
"""

import json
import random
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BANDS = [(0.03, 0.05), (0.05, 0.08), (0.08, 1.0)]
EACH = 8


def boxes(xml: str) -> list[tuple[int, int, int, int]]:
    """The bounding box of every text line's polygon in a PAGE file."""
    found = []
    for line in re.findall(r"<TextLine\b.*?<Coords points=\"([^\"]+)\"", Path(xml).read_text(encoding="utf-8"), re.S):
        points = [tuple(map(int, pair.split(","))) for pair in line.split()]
        found.append((min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)))
    return found


def main() -> None:
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").split("\n") if line]
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    for low, high in BANDS:
        band = [r for r in rows if r.get("fold") is not None and r["crossing"] == 0 and low <= abs(r["cut"] - r["fold"]) < high]
        random.Random(0).shuffle(band)
        tiles = []
        for row in band[:EACH]:
            scan = Image.open(row["scan"]).convert("RGB")
            pen = ImageDraw.Draw(scan)
            for box in boxes(row["xml"]):
                pen.rectangle(box, outline=(0, 160, 0), width=max(2, scan.width // 900))
            for x, colour in ((row["cut"], (255, 0, 0)), (row["fold"], (0, 0, 255))):
                pen.line([(x * scan.width, 0), (x * scan.width, scan.height)], fill=colour, width=max(4, scan.width // 300))
            scan.thumbnail((620, 520))
            framed = Image.new("RGB", (620, scan.height + 26), "white")
            framed.paste(scan, (0, 26))
            name = "/".join(Path(row["scan"]).parts[-2:])
            ImageDraw.Draw(framed).text((3, 3), f"{name}  off {abs(row['cut'] - row['fold']) * 100:.1f} %", fill="black", font=font)
            tiles.append(framed)
        heights = [max(t.height for t in tiles[k : k + 4]) for k in range(0, len(tiles), 4)]
        sheet, y = Image.new("RGB", (2480, sum(heights)), "white"), 0
        for k, height in zip(range(0, len(tiles), 4), heights, strict=True):
            for j, tile in enumerate(tiles[k : k + 4]):
                sheet.paste(tile, (j * 620, y))
            y += height
        sheet.save(out / f"off_{int(low * 100):02d}_{int(min(high, 0.99) * 100):02d}.jpg", quality=85)
        print(f"off {low} to {high}: {len(band):,} scans, {len(tiles)} drawn", flush=True)


if __name__ == "__main__":
    main()
