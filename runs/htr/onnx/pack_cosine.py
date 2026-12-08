"""Vision-output and first-step-logits cosine of the smaller packs against the float32 graphs, page by page.

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/pack_cosine.py \
      --model /mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader --root /mnt/scratch/gabriel/htr/onnx_1207 \
      --reference fp32_web --packs fp16 q8 q4 int8dyn q8v q4v \
      --pages /mnt/work/gabriel/htr/nemotron_parse_pages.dev.jsonl --every 97 --count 5 \
      --out /mnt/scratch/gabriel/htr/onnx_1207/pack_cosine.jsonl

The reference is the float32 ONNX pack, which parity.py shows equal to PyTorch float32 (cosine 1 to nine decimals),
so the numbers are in the units of parity.py. A vision encoder file that several packs share is run once a page.
Each row: pack, page, vision cosine, first-logits cosine and largest absolute difference, whether the first token
is the same, and the reference's margin between its two best first tokens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from run_onnx import HEAD_DIM, KV_HEADS, LAYERS, Sessions, decoder_step, embed, encode_page, load_sessions, preprocess
from transformers import AutoProcessor


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def first_logits(sessions: Sessions, features: np.ndarray, input_ids: np.ndarray) -> np.ndarray:
    empty = np.zeros((1, KV_HEADS, 0, HEAD_DIM), dtype=np.float32)
    past = [ort.OrtValue.ortvalue_from_numpy(empty) for _ in range(2 * LAYERS)]
    embeds = np.concatenate((features, embed(sessions, input_ids)), axis=1)
    return decoder_step(sessions, embeds, embeds.shape[1], past)[0].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reference", default="fp32_web")
    parser.add_argument("--packs", nargs="+", required=True)
    parser.add_argument("--pages", required=True, type=Path)
    parser.add_argument("--every", type=int, default=97)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    lines = [line for line in args.pages.read_text(encoding="utf-8").split("\n") if line]
    images = [json.loads(lines[index])["images"][0] for index in range(0, len(lines), args.every)][: args.count]
    names = [args.reference, *args.packs]
    sessions = {name: load_sessions(args.root / name) for name in names}
    with args.out.open("x", encoding="utf-8") as sink:
        for path in images:
            inputs = preprocess(processor, Image.open(path))
            features: dict[Path, np.ndarray] = {}
            logits: dict[str, np.ndarray] = {}
            vision: dict[str, np.ndarray] = {}
            for name in names:
                graph = (args.root / name / "vision_encoder.onnx").resolve()
                if graph not in features:
                    features[graph] = encode_page(
                        sessions[name], inputs["pixel_values"], inputs["image_sizes"], inputs["content_sizes"]
                    )
                vision[name] = features[graph]
                logits[name] = first_logits(sessions[name], vision[name], inputs["input_ids"])
            best = np.sort(logits[args.reference])[-2:]
            for name in args.packs:
                row = {
                    "pack": name,
                    "page": Path(path).name,
                    "vision_cosine": cosine(vision[name], vision[args.reference]),
                    "first_logits_cosine": cosine(logits[name], logits[args.reference]),
                    "first_logits_max_abs_diff": float(np.abs(logits[name] - logits[args.reference]).max()),
                    "first_token_same": bool(logits[name].argmax() == logits[args.reference].argmax()),
                    "reference_top1_margin": float(best[1] - best[0]),
                }
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
