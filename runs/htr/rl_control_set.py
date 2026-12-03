"""RL's control (CURATION E72, backlog GPU item 4): pilot 2b's 512 RL pages as a training set for our trainer (CPU).

Pilot 2b (``/mnt/scratch/gabriel/htr/rlvr/runs/pilot2b_1125_1641``) trained on the 512 pages its selection wrote to
``curriculum/rl_train.jsonl`` (picked from 2,048 targeted candidates of the bundle ``data_v2``). Every one of them is a
row of the SFT reader's own training set (``data/htr/nemotron_parse_pages.train.jsonl``, 49,491 pages), with the same
target text and the same image bytes (checked here, page by page). This writes those 512 rows as they stand there,
with their meta rows, so the fine-tune sees exactly the pages and labels RL saw, in the trainer's format:

    runs/htr/rl_control_data/rl_control.train.jsonl         the 512 chat samples (image paths unchanged)
    runs/htr/rl_control_data/rl_control.train.meta.jsonl    their meta rows, same order (htr-train reads it)
    runs/htr/rl_control_data/rl_control.train.options.json where it came from

    CUDA_VISIBLE_DEVICES="" python3 runs/htr/rl_control_set.py [OUT_DIR]

Refuses to write over a set that differs from what it would write.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN = Path("/mnt/scratch/gabriel/htr/rlvr/runs/pilot2b_1125_1641")
SFT_SET = Path("/mnt/work/gabriel/htr/nemotron_parse_pages.train.jsonl")
STEM = "rl_control.train"


def lines(path: Path) -> list[str]:
    """A JSON-lines file's lines (split at newlines only: a label may hold U+0085)."""
    text = path.read_text(encoding="utf-8").split("\n")
    return text[:-1] if text and text[-1] == "" else text


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "runs/htr/rl_control_data"
    curriculum = RUN / "curriculum"
    picked = [json.loads(line) for line in lines(curriculum / "rl_train.jsonl")]
    assert len(picked) == 512 and len({p["id"] for p in picked}) == 512, "pilot 2b's selection is not 512 pages"
    wanted = {p["id"]: p for p in picked}

    samples, metas = lines(SFT_SET), lines(SFT_SET.with_name(SFT_SET.stem + ".meta.jsonl"))
    assert len(samples) == len(metas)
    rows, meta_rows = [], []
    for sample, meta in zip(samples, metas, strict=True):
        page = json.loads(meta)["id"]
        if page not in wanted:
            continue
        row, rl = json.loads(sample), wanted[page]
        assert os.path.basename(row["images"][0]) == f"{page}.jpg", page
        assert row["messages"][1]["content"] == rl["target"], f"{page}: the SFT label is not RL's target"
        assert row["messages"][0]["content"] == "<image>" + rl["prompt"], f"{page}: another prompt"
        assert sha256(Path(row["images"][0])) == sha256(curriculum / rl["image"]), f"{page}: another image"
        rows.append(sample); meta_rows.append(meta)
    assert len(rows) == 512, f"{len(rows)} of 512 RL pages found in {SFT_SET}"

    text = "\n".join(rows) + "\n"; meta_text = "\n".join(meta_rows) + "\n"
    options = {
        "what": "pilot 2b's 512 RL pages (CURATION E72) as a supervised set: RL's control",
        "selection": str(curriculum / "rl_train.jsonl"),
        "selection_sha256": sha256(curriculum / "rl_train.jsonl"),
        "cut_from": str(SFT_SET),
        "cut_from_sha256": sha256(SFT_SET),
        "pages": len(rows),
        "checked": "each page's label equals RL's target, its prompt RL's, its image bytes RL's",
        "made_by": "runs/htr/rl_control_set.py",
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, content in ((f"{STEM}.jsonl", text), (f"{STEM}.meta.jsonl", meta_text),
                          (f"{STEM}.options.json", json.dumps(options, indent=1, ensure_ascii=False) + "\n")):
        path = out / name
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"{path} exists and differs from what this would write")
            continue
        path.write_text(content, encoding="utf-8")
    print(f"{len(rows)} pages in {out / (STEM + '.jsonl')}")


if __name__ == "__main__":
    main()
