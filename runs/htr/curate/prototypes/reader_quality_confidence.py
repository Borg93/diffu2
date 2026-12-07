"""The reader's token probabilities and a second reader's agreement, as features of the quality table (CURATION E89).

From ``reader_quality_probs.py``'s read: how sure the reader was of the text it wrote (the tokens of boxes and classes
are counted apart), over the page, over its least sure line and over its least sure run of 20 tokens. From
``reader_quality_second.py``'s read (optional): how far the second reader's text is from ours. Neither needs a truth
or an old label. Printed: the share of pages whose reading is the table's own, letter for letter.

    PYTHONPATH=/mnt/scratch/gabriel/src/Nemotron/src:runs/htr/curate/prototypes \
        /mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python runs/htr/curate/prototypes/reader_quality_confidence.py \
        TABLE.parquet PROBS.jsonl OUT.parquet [SECOND.jsonl]
"""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from nemotron.recipes.parse.document_rewards.baselines import _distance
from reader_quality_table import DEV, TEST, lines, page_text

LAYOUT_PIECE = re.compile(r"^<(?:x|y)_[0-9.]+>$|^<class_[A-Za-z-]+>$")
SECOND_LAYOUT = re.compile(r"!\[[a-z_]+\]\([0-9, ]+\)")  # LightOnOCR-3's grounding marks
RUN = 20
NEWLINE = "Ċ"


def lowest_run(values: np.ndarray, width: int) -> float:
    """The lowest mean over ``width`` values in a row (the whole, if shorter)."""
    if len(values) <= width:
        return float(values.mean()) if len(values) else 0.0
    sums = np.convolve(values, np.ones(width), mode="valid")
    return float(sums.min() / width)


def certainty(row: dict) -> dict[str, float]:
    """One page's features from its tokens' log-probabilities."""
    pieces = row["pieces"]
    layout = np.array([bool(LAYOUT_PIECE.match(piece)) or piece in ("</s>", "<s>", "<pad>") for piece in pieces])
    logp, second, entropy = (np.array(row[name], dtype=np.float64) for name in ("logp", "logp_second", "entropy"))
    first = np.array(row["logp_first"], dtype=np.float64)
    text, margin = logp[~layout], (first - second)[~layout]
    if not len(text):
        text, margin = np.zeros(1), np.zeros(1)
    by_line, held = [], []
    for piece, value, skip in zip(pieces, logp, layout, strict=True):
        if skip or NEWLINE in piece:
            if held:
                by_line.append(float(np.mean(held)))
            held = []
        if not skip:
            held.append(value)
    if held:
        by_line.append(float(np.mean(held)))
    by_line = np.array(by_line or [0.0])
    return {
        "logp_mean": float(text.mean()),
        "logp_min": float(text.min()),
        "logp_q05": float(np.quantile(text, 0.05)),
        "logp_q25": float(np.quantile(text, 0.25)),
        "unsure_share": float((text < np.log(0.5)).mean()),
        "doubtful_share": float((text < np.log(0.8)).mean()),
        "margin_mean": float(margin.mean()),
        "margin_q10": float(np.quantile(margin, 0.10)),
        "entropy_mean": float(entropy[~layout].mean()) if (~layout).any() else 0.0,
        "entropy_q90": float(np.quantile(entropy[~layout], 0.9)) if (~layout).any() else 0.0,
        "line_logp_min": float(by_line.min()),
        "line_logp_q10": float(np.quantile(by_line, 0.10)),
        "unsure_lines_share": float((by_line < np.log(0.7)).mean()),
        "run_logp_min": lowest_run(text, RUN),
        "layout_logp_mean": float(logp[layout].mean()) if layout.any() else 0.0,
        "overruled_share": float((logp[~layout] < first[~layout] - 1e-6).mean()) if (~layout).any() else 0.0,
    }


def second_text(answer: str) -> str:
    text = " ".join(SECOND_LAYOUT.sub("\n", answer).replace("#", " ").split())
    return unicodedata.normalize("NFC", text).strip()


def main() -> None:
    table, probs, out = pd.read_parquet(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists():
        raise FileExistsError(f"{out} exists: give a new file")
    read = {row["id"]: row for row in lines(probs)}
    first = {row["id"]: row["raw"] for path in (DEV, TEST) for row in lines(path)}
    second = {row["id"]: row["raw"] for row in lines(Path(sys.argv[4]))} if len(sys.argv) > 4 else {}
    found = []
    for page in table.page:
        if page not in read:
            continue
        ours = page_text(read[page]["raw"])
        row = {"page": page, "same_reading": page_text(first[page]) == ours, **certainty(read[page])}
        if page in second:
            other = second_text(second[page])
            row["second_distance"] = _distance(ours, other) / max(1, len(ours), len(other))
            row["second_chars_ratio"] = len(other) / max(1, len(ours))
            row["second_chars"] = len(other)
        found.append(row)
    frame = table.merge(pd.DataFrame(found), on="page")
    frame.to_parquet(out)
    print(
        f"written {out}: {len(frame)} of {len(table)} pages; the same reading as the table's on "
        f"{frame.same_reading.mean():.1%}; a second reading on {len(second)}"
    )


if __name__ == "__main__":
    main()
