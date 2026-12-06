"""Each of the 200 test pages on its original scan (CURATION E85): the part kept in colour, the rest dimmed, the cut in
red, the truth's line boxes in green (the kept page) and blue (the other page); sheets of tiles and a facts file.

    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python runs/htr/curate/prototypes/test_cuts_on_scans.py OUT_DIR

``ONLY=11,29`` draws those pages alone (by their number in the sorted ids), ``TILES=1050,30,2,2,1560`` sets the tile
height, label height, columns, rows and tile width, ``STEM`` the files' stem.
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from diffu_page.data import reader_pages as rp
from diffu_page.page.layout.pages import scan_pages, page_id, gutter

Image.MAX_IMAGE_PIXELS = None
ROOT = Path("/mnt/work/GT-Lejonet_HTR_202602"); OUT = Path(sys.argv[1])
meta = {}
for l in open("data/htr/nemotron_parse_pages.test.meta.jsonl").read().split("\n"):
    if l.strip(): m = json.loads(l); meta[m["id"]] = m
ids = sorted(json.loads(l)["id"] for l in open("runs/htr/nemotron_parse/test_read_selftrain2_norepeat10/pages.jsonl").read().split("\n") if l.strip())
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
import os
H, LAB, COLS, ROWS, TW = (int(v) for v in os.environ.get("TILES","560,30,4,4,800").split(","))
ONLY = set(os.environ.get("ONLY","").split(",")) - {""}
tiles, facts = [], []
for n, i in enumerate(ids, 1):
    m = meta[i]
    if ONLY and str(n) not in ONLY: continue
    found = list((ROOT / m["collection"]).glob(f"**/page/{Path(m['scan']).stem}.xml"))
    xml = next((x for x in found if page_id(x.relative_to(ROOT), type("P", (), {"side": m["side"]})()) == i), None)
    if xml is None: print("no xml for", i, len(found)); continue
    layout = rp.load_xml_layout(xml)
    scan_path = next(p for p in [xml.parent.parent / m["scan"], xml.parent / m["scan"]] if p.exists())
    scan = Image.open(scan_path).convert("RGB")
    pages = scan_pages(layout); page = next(p for p in pages if (p.side.value if p.side else None) == m["side"])
    x0, y0, x1, y1 = page.rect
    s = min(H / scan.height, TW / scan.width); small = scan.resize((round(scan.width * s), round(scan.height * s)))
    dim = ImageEnhance.Brightness(small).enhance(0.35); dim.paste(small.crop((round(x0 * s), 0, round(x1 * s), small.height)), (round(x0 * s), 0))
    d = ImageDraw.Draw(dim)
    for line in layout.lines:
        inside = x0 <= line.middle_x < x1
        d.rectangle([c * s for c in line.box], outline=(0, 200, 0) if inside else (60, 120, 255), width=1)
    if m["side"]:
        cut = x1 if m["side"] == "left" else x0
        d.line([(cut * s, 0), (cut * s, small.height)], fill=(255, 0, 0), width=3)
    tile = Image.new("RGB", (TW + 8, H + LAB + 8), "white"); ImageDraw.Draw(tile).text((4, 3), f"{n}. {i}  cut at {((x1 if m['side']=='left' else x0) / layout.width):.3f}" if m["side"] else f"{n}. {i}  whole scan {layout.width}x{layout.height}", fill="black", font=font)
    tile.paste(dim, ((TW - dim.width) // 2, LAB)); tiles.append(tile)
    other = [l for l in layout.lines if not (x0 <= l.middle_x < x1)]
    kept = [l for l in layout.lines if x0 <= l.middle_x < x1]
    g = gutter(layout)
    # how near the cut the nearest line of each side is, as a share of the scan's width
    if m["side"]:
        cutx = x1 if m["side"] == "left" else x0
        near_kept = min(abs((l.box[2] if m["side"] == "left" else l.box[0]) - cutx) for l in kept) / layout.width
        near_other = min((abs((l.box[0] if m["side"] == "left" else l.box[2]) - cutx) for l in other), default=float("nan")) / layout.width
    else: cutx = near_kept = near_other = float("nan")
    facts.append(dict(n=n, id=i, side=m["side"], width=layout.width, height=layout.height, cut=cutx / layout.width if m["side"] else None, kept_lines=len(kept), other_lines=len(other), gap_kept=near_kept, gap_other=near_other, scan=str(scan_path)))
for s0 in range(0, len(tiles), COLS * ROWS):
    part = tiles[s0:s0 + COLS * ROWS]; sheet = Image.new("RGB", (COLS * (TW + 8), ROWS * (H + LAB + 8)), "white")
    for k, t in enumerate(part): sheet.paste(t, ((k % COLS) * (TW + 8), (k // COLS) * (H + LAB + 8)))
    sheet.save(OUT / (os.environ.get("STEM","cut_on_scan")+f"_{s0 // (COLS * ROWS) + 1:02d}.jpg"), quality=85)
(OUT / (os.environ.get("STEM","cut_on_scan")+"_facts.json")).write_text(json.dumps(facts))
print(len(tiles), "tiles")
