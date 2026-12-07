"""The table a quality model for the reader's own reading is fitted on (CURATION E89): a row a held-out page.

The quality columns of the pools judge the old label. This judges our reader: the target is its real error on pages
with truth that it was never trained on, and every feature is read from its own answer and the page image, so the
same features exist for any page it reads, with or without an old label.

Pages: the 974 dev pages (5 whole volumes no training set holds; ``rlvr/eval/sft_dev974``) and the 199 test pages cut
at the fold (``nemotron_parse/test_read_foldcut_selftrain``), both read by the self-training fine-tune, checkpoint
3000. ``cer`` is edits over the truth's characters on the text ``eval_score.page_text`` makes of each side; ``bad``
is ``cer`` over 0.10.

    /mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python runs/htr/curate/prototypes/reader_quality_table.py OUT.parquet
"""

import json
import re
import sys
import unicodedata
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from nemotron.recipes.parse.document_rewards.baselines import _distance
from PIL import Image

DEV = Path("/mnt/scratch/gabriel/htr/rlvr/eval/sft_dev974/reads/hf_norepeat10.monitor.jsonl")
DEV_ROWS = Path("/mnt/scratch/gabriel/htr/rlvr/data_dev_all/monitor.jsonl")
TEST = Path("runs/htr/nemotron_parse/test_read_foldcut_selftrain/pages.jsonl")
TEST_ROWS = Path("data/htr/nemotron_parse_pages_foldcut200.test.jsonl")
TEST_META = Path("data/htr/nemotron_parse_pages_foldcut200.test.meta.jsonl")
PARTIAL_TRUTH = {"e6e45ddcae8c_right", "4c7c6e97ab16_left"}  # out of every test score since 6 Dec
LAYOUT = re.compile(r"<(?:x|y)_[0-9.]+>|<class_[A-Za-z-]+>")
TABLE = re.compile(r"\\begin\{tabular\}\{[^}]*\}|\\end\{tabular\}|\\linebreak\{\}|\\\\| & ")
BLOCK = re.compile(r"<x_([0-9.]+)><y_([0-9.]+)>(.*?)<x_([0-9.]+)><y_([0-9.]+)><class_([A-Za-z-]+)>", re.S)
BAD_OVER = 0.10


def lines(path: Path) -> list[dict]:
    """The file's rows, split at newlines alone (``str.splitlines`` also splits at U+0085 inside a label)."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def page_text(answer: str) -> str:
    """``eval_score.page_text``: the answer without boxes, classes and table marks, spaces single, NFC."""
    text = " ".join(TABLE.sub(" ", LAYOUT.sub("\n", answer)).replace("#", " ").split())
    return unicodedata.normalize("NFC", text).strip()


def repeated_share(words: list[str], n: int = 4) -> float:
    """The share of the text's ``n``-word runs that occur more than once (a loop repeats them)."""
    runs = Counter(tuple(words[k : k + n]) for k in range(len(words) - n + 1))
    return sum(count for count in runs.values() if count > 1) / max(1, sum(runs.values()))


def answer_features(raw: str) -> dict[str, float]:
    """What the reader's answer says about itself: its size, its blocks' boxes and the look of its text."""
    blocks = [(float(a), float(b), body, float(c), float(d), kind) for a, b, body, c, d, kind in BLOCK.findall(raw)]
    text = page_text(raw)
    words = text.split()
    rows = [row for _, _, body, _, _, _ in blocks for row in body.split("\n") if row.strip()]
    lengths = np.array([len(row) for row in rows] or [0])
    heights = np.array([(d - b) / max(1, body.count("\n") + 1) for _, b, body, _, d, _ in blocks] or [0.0])
    areas = np.array([max(0.0, c - a) * max(0.0, d - b) for a, b, _, c, d, _ in blocks] or [0.0])
    packed = len(zlib.compress(text.encode())) / max(1, len(text.encode()))
    return {
        "chars": len(text),
        "words": len(words),
        "lines": len(rows),
        "blocks": len(blocks),
        "classes": len({kind for *_, kind in blocks}),
        "text_blocks_share": sum(kind == "Text" for *_, kind in blocks) / max(1, len(blocks)),
        "unparsed_chars": len(page_text(BLOCK.sub("", raw))),
        "line_chars_median": float(np.median(lengths)),
        "line_chars_spread": float(lengths.std() / max(1.0, lengths.mean())),
        "short_lines_share": float((lengths < 10).mean()),
        "line_height_median": float(np.median(heights)),
        "line_height_spread": float(heights.std() / max(1e-6, heights.mean())),
        "box_area": float(areas.sum()),
        "box_area_largest": float(areas.max()),
        "box_left": min((a for a, *_ in blocks), default=0.0),
        "box_right": max((c for _, _, _, c, _, _ in blocks), default=0.0),
        "box_top": min((b for _, b, *_ in blocks), default=0.0),
        "box_bottom": max((d for *_, d, _ in blocks), default=0.0),
        "digit_share": sum(ch.isdigit() for ch in text) / max(1, len(text)),
        "upper_share": sum(ch.isupper() for ch in text) / max(1, len(text)),
        "other_share": sum(not (ch.isalnum() or ch.isspace()) for ch in text) / max(1, len(text)),
        "word_chars_mean": float(np.mean([len(word) for word in words])) if words else 0.0,
        "long_words_share": sum(len(word) > 18 for word in words) / max(1, len(words)),
        "distinct_words_share": len(set(words)) / max(1, len(words)),
        "repeated_runs_share": repeated_share(words),
        "compression": packed,
    }


def image_features(path: Path) -> dict[str, float]:
    """What the page image says without any reading: its size, how dark and how coloured it is, how much ink."""
    with Image.open(path) as image:
        width, height = image.size
        image.draft("RGB", (512, 512))
        small = image.convert("RGB").resize((256, 256))
    pixels = np.asarray(small, dtype=np.float32) / 255
    grey = pixels.mean(axis=2)
    return {
        "width": width,
        "height": height,
        "aspect": width / height,
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "saturation": float((pixels.max(axis=2) - pixels.min(axis=2)).mean()),
        "dark_share": float((grey < np.quantile(grey, 0.5) * 0.6).mean()),
        "edge_strength": float(np.abs(np.diff(grey, axis=1)).mean() + np.abs(np.diff(grey, axis=0)).mean()),
    }


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(f"{out} exists: give a new file")
    rows: list[dict] = []
    dev = {row["id"]: row for row in lines(DEV_ROWS)}
    for read in lines(DEV):
        row = dev[read["id"]]
        rows.append(
            {
                "page": read["id"],
                "part": "dev",
                "collection": row["collection"],
                "volume": f"{row['collection']}/{row['volume']}",
                "image": str(DEV_ROWS.parent / row["image"]),
                "truth": page_text(row["target"]),
                "raw": read["raw"],
                "tokens": read.get("tokens"),
            }
        )
    truth = {Path(row["images"][0]).stem: row for row in lines(TEST_ROWS)}
    meta = {row["id"]: row for row in lines(TEST_META)}
    for read in lines(TEST):
        if read["id"] in PARTIAL_TRUTH:
            continue
        row = truth[read["id"]]
        rows.append(
            {
                "page": read["id"],
                "part": "test",
                "collection": meta[read["id"]]["collection"],
                "volume": f"{meta[read['id']]['collection']}/{meta[read['id']]['volume']}",
                "image": row["images"][0],
                "truth": page_text(row["messages"][1]["content"]),
                "raw": read["raw"],
                "tokens": read.get("tokens"),
            }
        )
    table = []
    for row in rows:
        reading = page_text(row["raw"])
        edits = _distance(row["truth"], reading)
        cer = edits / max(1, len(row["truth"]))
        table.append(
            {
                **{name: row[name] for name in ("page", "part", "collection", "volume", "image", "tokens")},
                "truth_chars": len(row["truth"]),
                "edits": edits,
                "cer": cer,
                "bad": int(cer > BAD_OVER),
                **answer_features(row["raw"]),
                **image_features(Path(row["image"])),
            }
        )
    frame = pd.DataFrame(table)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out)
    for part, rows_of in frame.groupby("part"):
        print(
            f"{part}: {len(rows_of)} pages, {rows_of.volume.nunique()} volumes, pooled CER "
            f"{rows_of.edits.sum() / rows_of.truth_chars.sum():.2%}, median {rows_of.cer.median():.2%}, "
            f"bad {rows_of.bad.mean():.1%}"
        )
    print(f"written {out}: {len(frame)} pages, {frame.volume.nunique()} volumes, {frame.shape[1]} columns")


if __name__ == "__main__":
    main()
