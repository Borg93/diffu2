"""Score an ONNX pack's readings against the PyTorch readings of the same pages (CPU; the scorer's environment).

    HTR_RLVR_CONFIG=runs/htr/rlvr/grpo_htr.yaml PYTHONPATH=/mnt/scratch/gabriel/src/Nemotron/src:runs/htr/rlvr \
      /mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python runs/htr/onnx/score_reads.py \
      /mnt/scratch/gabriel/htr/onnx_1207/reads/fp16.test.jsonl \
      /mnt/scratch/gabriel/htr/rlvr/eval/full_1206_2231_s1024/reads/hf_norepeat10.test.jsonl \
      /mnt/scratch/gabriel/htr/onnx_1207/scores/fp16

READS may hold a subset of the split's pages. Writes under OUT: data/test.jsonl (the truth rows of those pages),
reference.test.jsonl (the reference's readings of them), pack.test.{tsv,json} and reference.test.{tsv,json}
(runs/htr/rlvr/eval_score.py), compare.json (runs/htr/rlvr/compare_eval.py: reference as base, pack as new) and
summary.json: pooled CER of both, box score of both, loops and caps, the share of identical answers and the
character agreement of the pack's raw answers with the reference's (1 - edits / the longer length, pooled).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from nemotron.recipes.parse.document_rewards.baselines import _distance

HERE = Path(__file__).resolve().parent
RLVR = HERE.parent / "rlvr"
DATA = Path("/mnt/scratch/gabriel/htr/rlvr/data_v2")


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip()]


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reads", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    reads = {row["id"]: row for row in rows_of(args.reads)}
    reference = {row["id"]: row for row in rows_of(args.reference) if row["id"] in reads}
    truth = [row for row in rows_of(args.data / f"{args.split}.jsonl") if row["id"] in reads]
    if not len(reads) == len(reference) == len(truth):
        raise ValueError("the reads, the reference and the truth do not hold the same pages")
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    dump = lambda rows: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)  # noqa: E731
    (args.out / "data" / f"{args.split}.jsonl").write_text(dump(truth), "utf-8")
    (args.out / f"reference.{args.split}.jsonl").write_text(dump(reference[row["id"]] for row in truth), "utf-8")
    for name, path in (("pack", args.reads), ("reference", args.out / f"reference.{args.split}.jsonl")):
        prefix = args.out / f"{name}.{args.split}"
        command = [
            sys.executable,
            str(RLVR / "eval_score.py"),
            str(path),
            args.split,
            str(prefix),
            "--data",
            str(args.out / "data"),
            "--checkpoint",
            f"{args.out.name}:{name}",
        ]
        subprocess.run(command, check=True)
    tsvs = [str(args.out / f"{name}.{args.split}.tsv") for name in ("reference", "pack")]
    subprocess.run(
        [sys.executable, str(RLVR / "compare_eval.py"), *tsvs, "--json", str(args.out / "compare.json")], check=True
    )
    edits = sum(_distance(reads[i]["raw"], reference[i]["raw"]) for i in reads)
    longer = sum(max(len(reads[i]["raw"]), len(reference[i]["raw"])) for i in reads)
    scored = {name: table(args.out / f"{name}.{args.split}.tsv") for name in ("pack", "reference")}
    summaries = {name: json.loads((args.out / f"{name}.{args.split}.json").read_text()) for name in scored}
    compared = next(iter(json.loads((args.out / "compare.json").read_text()).values()))
    summary = {
        "pages": len(reads),
        "identical_answers": sum(reads[i]["raw"] == reference[i]["raw"] for i in reads),
        "character_agreement": 1 - edits / max(1, longer),
        "cer_pack": 100 * summaries["pack"]["cer_pooled"],
        "cer_reference": 100 * summaries["reference"]["cer_pooled"],
        "pages_better_worse_same": [compared["all"][key] for key in ("better", "worse", "same_edits")],
        "gain_95": compared["all"]["gain_95"],
        "boxes_pack": sum(float(row["boxes"]) for row in scored["pack"]) / len(reads),
        "boxes_reference": sum(float(row["boxes"]) for row in scored["reference"]) / len(reads),
        "looped_pack": summaries["pack"]["pages_looped"],
        "looped_reference": summaries["reference"]["pages_looped"],
        "capped_pack": summaries["pack"]["pages_capped"],
        "seconds_mean": sum(row["seconds"] for row in reads.values()) / len(reads),
        "vision_seconds_mean": sum(row.get("vision_seconds", 0) for row in reads.values()) / len(reads),
        "decode_seconds_mean": sum(row.get("decode_seconds", 0) for row in reads.values()) / len(reads),
        "tokens_mean": sum(row["tokens"] for row in reads.values()) / len(reads),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
