"""The 200 test pages' scans cut at the fold seen in the scan, not between their labelled lines (CURATION E85).

    PYTHONPATH=runs/htr/curate/prototypes RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python \
        runs/htr/curate/prototypes/test_recut.py OUT_DIR
    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run diffu-reader-set --xml OUT_DIR/gt --model nemotron-parse \
        --split-from-gt-test-lists --gt-test-list test_0050 --cuts OUT_DIR/cuts.json \
        --out data/htr/nemotron_parse_pages_foldcut.jsonl
    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python runs/htr/curate/prototypes/test_recut.py gather \
        data/htr/nemotron_parse_pages_foldcut.jsonl data/htr/nemotron_parse_pages_foldcut200.jsonl

For every scan one of the 200 test pages (``runs/htr/verify/test_pages_200.txt``) is cut from: the fold line the placer
of E31 finds within 6 % of the middle (``cut_place.place``), and the labelled lines whose boxes cross it. A scan with
lines across its fold is not two pages (``across``: left out); one with a fold line is cut there (``cuts.json``, as
``diffu-reader-set --cuts`` reads it); one without keeps the cut its lines give. ``OUT_DIR/gt`` is the GT's tree with
those scans alone (links), so the set builder gives the pages the ids they have; ``OUT_DIR/scans.json`` says what
became of each scan.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cut_place

from diffu_page.data import reader_pages
from diffu_page.page.layout.pages import digest, gutter

GT = Path("/mnt/work/GT-Lejonet_HTR_202602")
BAND = 0.06  # the fold is looked for this share of the width to either side of the middle
REACH = 0.015  # a line crosses the fold when its box reaches this share of the width beyond it on both sides
ACROSS = 3  # this many lines across the fold: the scan is written across it


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _wanted() -> set[str]:
    listed = Path("runs/htr/verify/test_pages_200.txt").read_text(encoding="utf-8").split("\n")
    return {line.strip() for line in listed if line.strip() and not line.startswith("#")}


def gather(built: Path, out: Path) -> None:
    """The 200's pages of the set ``built`` (the builder's two files: a volume whose test list lies in its second
    export comes out on the training side) as one test set ``out``, in the order of their ids."""
    wanted, kept, base = _wanted(), [], built.with_suffix("")
    for side in ("", ".test"):
        rows = Path(f"{base}{side}.jsonl").read_text(encoding="utf-8").split("\n")
        for row, meta in zip([row for row in rows if row], _lines(Path(f"{base}{side}.meta.jsonl")), strict=True):
            if meta["id"] in wanted:
                kept.append((meta["id"], row, json.dumps(meta, ensure_ascii=False)))
    kept.sort()
    out.with_name(f"{out.stem}.test.jsonl").write_text("\n".join(row for _, row, _ in kept) + "\n", encoding="utf-8")
    out.with_name(f"{out.stem}.test.meta.jsonl").write_text(
        "\n".join(meta for *_, meta in kept) + "\n", encoding="utf-8"
    )
    print(
        f"{len(kept)} of the {len(wanted)} test pages -> {out.stem}.test.jsonl; not among them: {sorted(wanted - {i for i, *_ in kept})}"
    )


def widen() -> None:
    cut_place.BAND = BAND


def placed(scan: str) -> tuple[float, float] | None:
    return cut_place.place(scan, 0.5)


def main() -> None:
    out = Path(sys.argv[1])
    wanted = _wanted()
    metas = _lines(Path("data/htr/nemotron_parse_pages.test.meta.jsonl"))
    scans: dict[Path, dict] = {}
    for meta in metas:
        if meta["id"] not in wanted:
            continue
        stem = Path(meta["scan"]).stem
        for xml in (GT / meta["collection"]).glob(f"**/page/{stem}.xml"):
            if digest(xml.relative_to(GT).as_posix()) + (f"_{meta['side']}" if meta["side"] else "") == meta["id"]:
                scans.setdefault(xml, {"stem": stem, "name": meta["scan"], "pages": []})["pages"].append(meta["id"])
    xmls = sorted(scans)
    images = [
        str(next(p for p in (xml.parent.parent / scans[xml]["name"], xml.parent / scans[xml]["name"]) if p.exists()))
        for xml in xmls
    ]
    with ProcessPoolExecutor(8, initializer=widen) as pool:
        folds = list(pool.map(placed, images))
    cuts: dict[str, float] = {}
    for xml, image, fold in zip(xmls, images, folds, strict=True):
        entry = scans[xml]
        layout = reader_pages.load_xml_layout(xml)
        lines_cut = gutter(layout)
        entry |= {"xml": str(xml), "image": image, "lines_cut": None if lines_cut is None else lines_cut / layout.width}
        if lines_cut is None:  # a single sheet: no cut before, none now
            entry["fate"] = "whole"
            continue
        x, stands = fold
        found = stands >= cut_place.CLEAR
        reach = REACH * layout.width
        crossing = sum(
            line.box[0] < x * layout.width - reach and line.box[2] > x * layout.width + reach for line in layout.lines
        )
        entry |= {"fold": x if found else None, "stands": stands, "crossing": crossing}
        if not found:
            entry["fate"] = "lines"
        elif crossing >= ACROSS:
            entry["fate"] = "across"
        else:
            entry["fate"] = "fold"
            assert cuts.setdefault(entry["stem"], x) == x, entry["stem"]
    tree = out / "gt"
    for xml, image in zip(xmls, images, strict=True):
        if scans[xml]["fate"] == "across":
            continue
        for source in (xml, Path(image), *xml.parent.glob("test_*")):
            link = tree / source.relative_to(GT)
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(source)
    (out / "cuts.json").write_text(json.dumps(cuts, indent=1), encoding="utf-8")
    (out / "scans.json").write_text(json.dumps(list(scans.values()), indent=1), encoding="utf-8")
    fates = [entry["fate"] for entry in scans.values()]
    print(
        f"{len(scans)} scans of {sum(len(e['pages']) for e in scans.values())} test pages: "
        + ", ".join(f"{fates.count(f)} {f}" for f in ("fold", "lines", "across", "whole"))
    )
    for entry in scans.values():
        if entry.get("crossing"):
            print(
                f"   {entry['fate']:7s} {entry['pages']} lines across the fold: {entry['crossing']}, fold {entry['fold']}, lines' cut {entry['lines_cut']:.3f}"
            )


if __name__ == "__main__":
    if sys.argv[1] == "gather":
        gather(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
