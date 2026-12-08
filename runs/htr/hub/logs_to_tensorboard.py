"""Write the published reader's training logs (exported from Trackio) as TensorBoard event files, one folder per
stage, so the Hugging Face model page shows them under "Training metrics".

    python logs_to_tensorboard.py LOGS_DIR OUT_DIR

LOGS_DIR holds pretrain.csv, pretrain_dev_cer.csv, finetune.csv, finetune_dev_cer.csv and rl_history.jsonl.
The same tag names are used in every stage (train/loss, eval/dev_cer, ...) so the stages overlay in one chart.
"""

import csv
import json
import math
import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def write_csv(writer: SummaryWriter, path: Path, step_column: str) -> int:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rows.sort(key=lambda row: float(row[step_column]))
    count = 0
    for row in rows:
        step = int(float(row[step_column]))
        for name, text in row.items():
            if name in (step_column, "step", "train/global_step"):
                continue
            value = number(text)
            if value is not None:
                writer.add_scalar(name, value, step)
                count += 1
    return count


def write_rl(writer: SummaryWriter, path: Path) -> int:
    count = 0
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        record = json.loads(line)
        prefix = "eval" if record["phase"] == "validation" else "train"
        for name, value in record["metrics"].items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                writer.add_scalar(f"{prefix}/{name}", value, record["step"])
                count += 1
    return count


def main() -> None:
    logs, out = Path(sys.argv[1]), Path(sys.argv[2])
    for stage in ("pretrain", "finetune"):
        writer = SummaryWriter(out / stage)
        # Trainer rows: the optimiser step is train/global_step; dev CER rows carry it as step.
        n = write_csv(writer, logs / f"{stage}.csv", "train/global_step")
        n += write_csv(writer, logs / f"{stage}_dev_cer.csv", "step")
        writer.close()
        print(stage, n, "values")
    writer = SummaryWriter(out / "rl")
    print("rl", write_rl(writer, logs / "rl_history.jsonl"), "values")
    writer.close()


if __name__ == "__main__":
    main()
