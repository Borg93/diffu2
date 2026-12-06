"""The GT's openings: how far the cut their labelled lines give lies from the fold seen in the scan (CURATION E85).

    PYTHONPATH=runs/htr/curate/prototypes RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python \
        runs/htr/curate/prototypes/gt_cuts_counted.py OUT.jsonl [WORKERS]

For every scan of the GT that the set builder cuts in two (``gutter`` gives a cut): the fold line the placer of E31
finds within 6 % of the middle, and how many labelled lines' boxes cross it, as ``test_recut.py`` does for the test
pages. One line a scan in ``OUT.jsonl``; a scan there before is not done again.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cut_place

from diffu_page.data import reader_pages
from diffu_page.page.layout.pages import gutter

GT = Path("/mnt/work/GT-Lejonet_HTR_202602")
BAND = 0.06
REACH = 0.015


def widen() -> None:
    cut_place.BAND = BAND


def looked(pair: tuple[str, str]) -> dict:
    xml, scan = pair
    try:
        layout = reader_pages.load_xml_layout(Path(xml))
        cut = gutter(layout)
        if cut is None:
            return {"xml": xml, "scan": scan, "cut": None}
        placed = cut_place.place(scan, 0.5)
        if placed is None:
            return {"xml": xml, "scan": scan, "cut": cut / layout.width, "error": "the scan cannot be opened"}
        fold, stands = placed
        found = stands >= cut_place.CLEAR
        x, reach = fold * layout.width, REACH * layout.width
        crossing = sum(line.box[0] < x - reach and line.box[2] > x + reach for line in layout.lines)
        return {"xml": xml, "scan": scan, "cut": cut / layout.width, "fold": fold if found else None,
                "stands": stands, "crossing": crossing if found else None, "lines": len(layout.lines)}  # fmt: skip
    except Exception as error:  # noqa: BLE001 - a scan that cannot be looked at is counted, not a reason to stop
        return {"xml": xml, "scan": scan, "error": f"{type(error).__name__}: {error}"[:200]}


def main() -> None:
    out, workers = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8
    done = {json.loads(line)["xml"] for line in out.read_text(encoding="utf-8").split("\n") if line.strip()} if out.exists() else set()
    labels, _ = reader_pages.label_files(GT)
    pairs = [(str(label.path), str(label.scan)) for label in labels if str(label.path) not in done]
    print(f"{len(labels)} scans, {len(done)} looked at before", flush=True)
    with ProcessPoolExecutor(workers, initializer=widen) as pool, out.open("a", encoding="utf-8") as file:
        for n, row in enumerate(pool.map(looked, pairs, chunksize=16), 1):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 2000 == 0:
                file.flush()
                print(f"{n} of {len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
