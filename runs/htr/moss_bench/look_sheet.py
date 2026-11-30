"""The same part of one set40 page from several runs, side by side, to look at (27 Nov).

    python look_sheet.py PAGE RUN,RUN,... x0,y0,x1,y1 OUT.jpg

PAGE is the captured page's number (0-11); a RUN is one of our runs' folders (R, F, K12, ...) or an SGLang run's name
(exact, stack_mxfp8, ...); the box is in fractions of the page.
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from diffu_page.cli.generate import page_groups, plan_groups
from diffu_page.draw.jobs import read_page_jobs

B = Path("/mnt/scratch/gabriel/moss_bench")
O = B / "set40/out"
OURS = {"R", "F", "K12", "K06", "K24", "K12F", "D"}


def main() -> None:
    k, runs, box, out = int(sys.argv[1]), sys.argv[2].split(","), [float(x) for x in sys.argv[3].split(",")], sys.argv[4]
    pages = read_page_jobs(B / "set40/jobs.jsonl", presets={}, loras={})
    job = [job for _, job in plan_groups(pages, page_groups(pages))[0]][k]
    tiles = []
    for run in runs:
        image = Image.open(O / f"{run}/{job.name}.jpg" if run in OURS else O / f"sglang_{run}/page_{k}.jpg").convert("RGB")
        w, h = image.size
        tile = image.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
        tile = tile.resize((900, tile.height * 900 // tile.width))
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, 360, 34), fill="white")
        draw.text((6, 4), run, fill="red", font=ImageFont.load_default(size=26))
        tiles.append(tile)
    height = max(tile.height for tile in tiles)
    sheet = Image.new("RGB", (1810, (height + 10) * ((len(tiles) + 1) // 2)), "grey")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 2) * 910, (i // 2) * (height + 10)))
    sheet.save(out, quality=90)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
