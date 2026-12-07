"""The calibration scans' old labels against the truth, a page of an opening at a time (CURATION E91).

``diffu-curate calibration`` judges a scan whole. A training image is one page, so here the same matching of old and
true lines is split at the scan's cut (``kumo_cal/cuts.json``, the cut the calibration pages were built with): each
side gets its own matched, missed and astray lines, its matched lines' error rate, and ``bad`` by the scan's rule
(over a tenth of the matched lines' characters wrong, of the true lines missed, or of the old lines astray). A side
without any line, old or true, is no page. The scan's own numbers are kept beside (``scan_bad``), and the page's id in
the calibration page set with the reader's disagreement on that page.

    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python runs/htr/curate/prototypes/page_calibration.py OUT.parquet
"""

import json
import sys
from pathlib import Path

import pandas as pd

from diffu_curate.alto import AltoLine, read_alto
from diffu_curate.calibration import match_lines, truth_scans
from diffu_curate.settings import CurateSettings
from diffu_page.quality.readback import levenshtein

QUALITY = Path("/mnt/scratch/gabriel/htr/quality")
CUTS = Path("/mnt/scratch/gabriel/htr/kumo_cal/cuts.json")
PAGES = Path("/mnt/scratch/gabriel/htr/kumo_cal_nemotron/pages.meta.jsonl")
READ = Path("runs/htr/curate/pool_read/kumo_cal_disagreement.parquet")
BAD_OVER = 0.10


def side_of(line: AltoLine, width: float, cut: float | None) -> str:
    """The side of the cut a line's middle lies on; ``whole`` for a scan that is not cut."""
    if cut is None:
        return "whole"
    return "left" if (line.box[0] + line.box[2]) / 2 < cut * width else "right"


def add(sides: dict[str, dict[str, int]], side: str, name: str, amount: int = 1) -> None:
    """Count ``amount`` more of ``name`` on ``side``."""
    held = sides.setdefault(side, dict.fromkeys(("old_lines", "true_lines", "matched", "errors", "chars"), 0))
    held[name] += amount


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(f"{out} exists: give a new file")
    settings = CurateSettings()
    scans = pd.read_parquet(QUALITY / "calibration.parquet", columns=["scan", "pool", "volume", "bad", "cer_matched"])
    cuts = json.loads(CUTS.read_text(encoding="utf-8"))
    truths = {
        scan.scan: scan.truth
        for pool in settings.pools.values()
        for scan in truth_scans(settings.ground_truth, pool, settings.test_list)
    }
    rows = []
    for count, scan in enumerate(scans.itertuples()):
        old, true = read_alto(settings.pool(scan.pool).label_file(scan.scan)), read_alto(truths[scan.scan])
        cut = cuts.get(scan.scan)
        sides: dict[str, dict[str, int]] = {}

        for line in old.lines:
            add(sides, side_of(line, old.width, cut), "old_lines")
        for line in true.lines:
            add(sides, side_of(line, true.width, cut), "true_lines")
        split = 0
        for i, j, _ in match_lines(old.lines, true.lines):
            side = side_of(true.lines[j], true.width, cut)
            split += side != side_of(old.lines[i], old.width, cut)
            add(sides, side, "matched")
            add(sides, side, "errors", levenshtein(old.lines[i].text, true.lines[j].text))
            add(sides, side, "chars", len(true.lines[j].text))
        for side, held in sides.items():
            missed = held["true_lines"] - held["matched"]
            astray = max(0, held["old_lines"] - held["matched"])  # a pair across the cut counts on the true line's side
            cer = held["errors"] / max(1, held["chars"])
            shares = missed / max(1, held["true_lines"]), astray / max(1, held["old_lines"])
            rows.append(
                {
                    "scan": scan.scan,
                    "side": side,
                    "pool": scan.pool,
                    "volume": scan.volume,
                    **held,
                    "missed": missed,
                    "astray": astray,
                    "cer_matched": cer,
                    "missed_share": shares[0],
                    "astray_share": shares[1],
                    "bad": int(cer > BAD_OVER or shares[0] > BAD_OVER or shares[1] > BAD_OVER),
                    "pairs_across_cut": split,
                    "scan_bad": int(scan.bad),
                    "scan_cer_matched": scan.cer_matched,
                }
            )
        if count % 500 == 0:
            print(count, rows[-1], flush=True)
    pages = pd.DataFrame(rows)
    ids = pd.DataFrame(json.loads(line) for line in PAGES.read_text(encoding="utf-8").split("\n") if line)
    ids = ids.assign(scan=ids.scan.str.rsplit(".", n=1).str[0])[["id", "scan", "side"]]
    read = pd.read_parquet(READ)[["id", "label_chars", "read_chars", "edits", "finish", "disagreement"]]
    pages = pages.merge(ids, on=["scan", "side"], how="left").merge(read, on="id", how="left")
    pages.to_parquet(out)
    print(
        f"written {out}: {len(pages)} pages of {pages.scan.nunique()} scans; {pages.id.notna().sum()} in the page set"
    )


if __name__ == "__main__":
    main()
