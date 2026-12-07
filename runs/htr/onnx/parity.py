"""Parity of the ONNX export with the PyTorch model: plain greedy token ids, float32, CPU.

Ten pages (every 97th line of the dev file), 300 new tokens each:

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/parity.py \
      --model /mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader \
      --onnx /mnt/scratch/gabriel/htr/onnx_1207/fp32 \
      --pages /mnt/work/gabriel/htr/nemotron_parse_pages.dev.jsonl --every 97 --count 10 \
      --max-new-tokens 300 --out /mnt/scratch/gabriel/htr/onnx_1207/parity_10pages.jsonl

One long page to its natural end (the dev row with the longest reference text):

    ... parity.py (same --model --onnx --pages) --longest --max-new-tokens 3000 \
      --out /mnt/scratch/gabriel/htr/onnx_1207/parity_long.jsonl

Both sides decode with argmax only: repetition penalty 1.0, no n-gram blocking, no forced end token.
Seconds are the vision encoder plus the decoding loop; loading and preprocessing are not counted.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from run_onnx import PROMPT, Sessions, load_sessions, read_page
from transformers import AutoModel, AutoProcessor


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def first_difference(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token, None when the sequences are identical."""
    for index, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def select_rows(path: Path, every: int, count: int, longest: bool) -> list[tuple[int, dict]]:
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line]
    if longest:
        rows = [json.loads(line) for line in lines]
        index = max(range(len(rows)), key=lambda i: len(rows[i]["messages"][-1]["content"]))
        return [(index, rows[index])]
    return [(index, json.loads(lines[index])) for index in range(0, len(lines), every)][:count]


def use_plain_greedy(model: torch.nn.Module) -> None:
    """Switch off what generation_config.json adds to argmax, on this process's copy of the model.

    Passing forced_eos_token_id=None to generate() does not work: None means "take the model's default".
    """
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.forced_eos_token_id = None
    model.generation_config.no_repeat_ngram_size = 0
    model.generation_config.do_sample = False
    model.generation_config.num_beams = 1


def torch_greedy(model: torch.nn.Module, inputs: dict[str, torch.Tensor], max_new_tokens: int):
    return model.generate(**inputs, max_new_tokens=max_new_tokens, output_logits=True, return_dict_in_generate=True)


def compare_page(
    model: torch.nn.Module, processor: AutoProcessor, sessions: Sessions, image_path: str, max_new_tokens: int
) -> dict:
    inputs = processor(
        images=[Image.open(image_path).convert("RGB")], text=PROMPT, return_tensors="pt", add_special_tokens=False
    )
    start = time.perf_counter()
    with torch.no_grad():
        reference = torch_greedy(model, inputs, max_new_tokens)
    torch_seconds = time.perf_counter() - start
    torch_ids = reference.sequences[0].tolist()
    torch_logits = reference.logits[0][0].numpy()
    with torch.no_grad():
        torch_features, _ = model.encoder(inputs["pixel_values"], inputs["image_sizes"], inputs["content_sizes"])

    start = time.perf_counter()
    decoded = read_page(sessions, {name: value.numpy() for name, value in inputs.items()}, max_new_tokens)
    onnx_seconds = time.perf_counter() - start

    difference = first_difference(torch_ids, decoded.ids)
    prompt_length = inputs["input_ids"].shape[1]
    top2 = np.sort(torch_logits)[-2:]
    return {
        "image": image_path,
        "image_size_hw": inputs["image_sizes"][0].tolist(),
        "content_size_hw": inputs["content_sizes"][0].tolist(),
        "prefix_length": int(torch_features.shape[1]),
        "torch_new_tokens": len(torch_ids) - prompt_length,
        "onnx_new_tokens": len(decoded.ids) - prompt_length,
        "ended_with_eos": torch_ids[-1] == 2,
        "identical": difference is None,
        "first_difference": difference,
        "first_logits_max_abs_diff": float(np.abs(torch_logits - decoded.first_logits).max()),
        "first_logits_cosine": cosine(torch_logits, decoded.first_logits),
        "first_logits_top1_margin": float(top2[1] - top2[0]),
        "vision_max_abs_diff": float(np.abs(torch_features.numpy() - decoded.image_features).max()),
        "vision_cosine": cosine(torch_features.numpy(), decoded.image_features),
        "torch_seconds": round(torch_seconds, 2),
        "onnx_seconds": round(onnx_seconds, 2),
        "torch_ids": torch_ids,
        "onnx_ids": decoded.ids,
        "text_start": processor.decode(decoded.ids[prompt_length : prompt_length + 60]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--pages", required=True, type=Path)
    parser.add_argument("--every", type=int, default=97)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--longest", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    model = AutoModel.from_pretrained(str(args.model), trust_remote_code=True, dtype=torch.float32).eval()
    use_plain_greedy(model)
    sessions = load_sessions(args.onnx)
    with args.out.open("x", encoding="utf-8") as sink:
        for index, row in select_rows(args.pages, args.every, args.count, args.longest):
            result = {"line": index, **compare_page(model, processor, sessions, row["images"][0], args.max_new_tokens)}
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            sink.flush()
            shown = {k: v for k, v in result.items() if k not in ("torch_ids", "onnx_ids", "image")}
            print(json.dumps(shown, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
