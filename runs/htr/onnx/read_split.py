"""Read a split's pages with one ONNX pack, decoded as the published scores decode; rows as eval_read.py writes.

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/read_split.py \
      --model /mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader \
      --onnx /mnt/scratch/gabriel/htr/onnx_1207/fp16 --split test \
      --out /mnt/scratch/gabriel/htr/onnx_1207/reads/fp16.test.jsonl [--limit 10] [--every 3] [--shard 0/3] \
      [--features DIR] [--features-only]

The decoding is runs/htr/rlvr/eval_read.py's Transformers reader (hf_norepeat10): greedy with the checkpoint's
generation config (repetition penalty 1.1, forced </s> at the limit), no 10-gram twice, at most 4,000 new tokens.
Rows: id, raw, tokens, finish, ended, seconds (vision + decoding), max_tokens, and vision_seconds / decode_seconds.
The file is appended a page at a time; pages already in it are not read again.

--features DIR keeps each page's prefix embeddings (float16 .npy; exact for a float16 vision encoder) so that packs
which share a vision encoder run it once: a first run with --features-only fills DIR, later runs decode from it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from run_onnx import EOS, PUBLISHED, encode_page, greedy, load_sessions
from transformers import AutoProcessor

DATA = Path("/mnt/scratch/gabriel/htr/rlvr/data_v2")
MAX_NEW = 4000
PARTIAL = ("e6e45ddcae8c_right", "4c7c6e97ab16_left")  # truth holds part of the page only (compare_eval.py)


def pages(data: Path, split: str) -> list[dict]:
    rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text("utf-8").split("\n") if line.strip()]
    for row in rows:
        row["image"] = str((data / row["image"]).resolve())
    return rows


def clean(raw: str) -> str:
    return raw.replace("</s>", "").replace("<s>", "").replace("<pad>", "")


def selected(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.no_partial:
        rows = [row for row in rows if row["id"] not in PARTIAL]
    rows = rows[:: args.every][: args.limit]
    index, count = (int(part) for part in args.shard.split("/"))
    return rows[index::count]


def features_of(sessions, inputs: dict[str, np.ndarray], cache: Path | None, page: str) -> tuple[np.ndarray, float]:
    """The page's prefix embeddings and the seconds the vision encoder took (from the cache when it is there)."""
    if cache is not None and (cache / f"{page}.npy").is_file():
        seconds = json.loads((cache / f"{page}.json").read_text("utf-8"))["vision_seconds"]
        return np.load(cache / f"{page}.npy").astype(np.float32), seconds
    started = time.perf_counter()
    features = encode_page(sessions, inputs["pixel_values"], inputs["image_sizes"], inputs["content_sizes"])
    seconds = round(time.perf_counter() - started, 2)
    if cache is not None:
        half = features.astype(np.float16)
        if not np.array_equal(half.astype(np.float32), features):
            raise ValueError("the vision encoder's output is not exact in float16: do not cache it")
        np.save(cache / f"{page}.tmp.npy", half)
        (cache / f"{page}.tmp.npy").replace(cache / f"{page}.npy")
        (cache / f"{page}.json").write_text(json.dumps({"vision_seconds": seconds}) + "\n", "utf-8")
    return features, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("test", "monitor"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--shard", default="0/1", help="I/N: this process reads every Nth selected page from I")
    parser.add_argument("--no-partial", action="store_true", help="leave the two partial-truth test pages out")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--features-only", action="store_true")
    args = parser.parse_args()
    rows = selected(pages(args.data, args.split), args)
    if args.features:
        args.features.mkdir(parents=True, exist_ok=True)
    have: set[str] = set()
    if args.out and args.out.is_file():
        have = {json.loads(line)["id"] for line in args.out.read_text("utf-8").split("\n") if line.strip()}
    cached = args.features is not None and all((args.features / f"{row['id']}.json").is_file() for row in rows)
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    sessions = load_sessions(args.onnx, vision=not cached)
    for row in rows:
        if row["id"] in have:
            continue
        with Image.open(row["image"]) as image:
            batch = processor(
                images=[image.convert("RGB")], text=row["prompt"], return_tensors="pt", add_special_tokens=False
            )
        inputs = {name: value.numpy() for name, value in batch.items()}
        features, vision_seconds = features_of(sessions, inputs, args.features, row["id"])
        if args.features_only:
            print(row["id"], vision_seconds, flush=True)
            continue
        started = time.perf_counter()
        decoded = greedy(sessions, features, inputs["input_ids"], MAX_NEW, rule=PUBLISHED)
        decode_seconds = round(time.perf_counter() - started, 2)
        new = len(decoded.ids) - inputs["input_ids"].shape[1]
        answer = processor.batch_decode([decoded.ids], skip_special_tokens=False)[0].split(row["prompt"], 1)[-1]
        capped = new >= MAX_NEW
        result = {
            "id": row["id"],
            "raw": clean(answer),
            "tokens": new,
            "finish": "length" if capped else "stop",
            "ended": decoded.ids[-1] == EOS and not capped,
            "seconds": round(vision_seconds + decode_seconds, 2),
            "max_tokens": MAX_NEW,
            "vision_seconds": vision_seconds,
            "decode_seconds": decode_seconds,
            "new_ids": decoded.ids[inputs["input_ids"].shape[1] :],
        }
        with args.out.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(row["id"], new, result["seconds"], flush=True)


if __name__ == "__main__":
    main()
