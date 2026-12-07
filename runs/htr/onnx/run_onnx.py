"""Greedy decoding of the reader's three ONNX graphs on onnxruntime (CPU), with the KV cache.

Run on one image (prints the decoded page):

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/run_onnx.py \
      --model /mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader \
      --onnx /mnt/scratch/gabriel/htr/onnx_1207/fp32 --image PAGE.jpg --max-new-tokens 300

Preprocessing and tokenization are the Hugging Face processor of the model folder. The loop is plain
greedy: argmax, no repetition penalty, no n-gram blocking, no forced end token at the length limit
(the checkpoint's generation_config.json asks for repetition_penalty 1.1 and a forced </s>).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import onnxruntime as ort
from PIL import Image
from transformers import AutoProcessor

PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
PATCH = 16
LAYERS = 10
KV_HEADS = 8
HEAD_DIM = 64
EOS = 2


class Sessions(NamedTuple):
    vision: ort.InferenceSession
    embed: ort.InferenceSession
    decoder: ort.InferenceSession


class Decoded(NamedTuple):
    ids: list[int]  # prompt + generated, like model.generate
    first_logits: np.ndarray  # [vocab], logits of the first generated position
    image_features: np.ndarray  # [1, prefix, 1024]


def load_sessions(folder: Path, threads: int | None = None) -> Sessions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads or int(os.environ.get("OMP_NUM_THREADS", "16"))
    providers = ["CPUExecutionProvider"]

    def load(name: str) -> ort.InferenceSession:
        return ort.InferenceSession(str(folder / name), sess_options=options, providers=providers)

    return Sessions(load("vision_encoder.onnx"), load("embed_tokens.onnx"), load("decoder_model_merged.onnx"))


def encode_page(
    sessions: Sessions, pixel_values: np.ndarray, image_sizes: np.ndarray, content_sizes: np.ndarray
) -> np.ndarray:
    """Packed patches [N, 768] of one page -> prefix embeddings [1, N/4 + 1, 1024]."""
    if len(image_sizes) != 1:
        raise ValueError("one page per call")
    height, width = (int(v) for v in image_sizes[0])
    if min(int(v) for v in content_sizes[0]) <= PATCH:
        raise ValueError("content of at most 16 px on a side: the single-patch position branch is not exported")
    grid = pixel_values.reshape(height // PATCH, width // PATCH, 768).astype(np.float32)
    feeds = {"pixel_values": grid, "content_sizes": content_sizes.astype(np.int64)}
    return sessions.vision.run(["image_features"], feeds)[0]


def embed(sessions: Sessions, ids: np.ndarray) -> np.ndarray:
    return sessions.embed.run(["inputs_embeds"], {"input_ids": ids.astype(np.int64)})[0]


def decoder_step(
    sessions: Sessions, embeds: np.ndarray, total: int, past: list[ort.OrtValue]
) -> tuple[np.ndarray, list[ort.OrtValue]]:
    """One decoder call; the cache stays in OrtValues so that it is not copied to numpy."""
    feeds = {
        "inputs_embeds": ort.OrtValue.ortvalue_from_numpy(embeds),
        "attention_mask": ort.OrtValue.ortvalue_from_numpy(np.ones((1, total), dtype=np.int64)),
    }
    for index in range(LAYERS):
        feeds[f"past_key_values.{index}.key"] = past[2 * index]
        feeds[f"past_key_values.{index}.value"] = past[2 * index + 1]
    names = [output.name for output in sessions.decoder.get_outputs()]
    outputs = sessions.decoder.run_with_ort_values(names, feeds)
    return outputs[0].numpy()[0, -1], list(outputs[1:])


def greedy(
    sessions: Sessions, image_features: np.ndarray, input_ids: np.ndarray, max_new_tokens: int, eos: int = EOS
) -> Decoded:
    """Argmax decoding; stops after the end token or at max_new_tokens."""
    empty = np.zeros((1, KV_HEADS, 0, HEAD_DIM), dtype=np.float32)
    past = [ort.OrtValue.ortvalue_from_numpy(empty) for _ in range(2 * LAYERS)]
    ids = [int(v) for v in input_ids[0]]
    embeds = np.concatenate((image_features, embed(sessions, input_ids)), axis=1)
    total = embeds.shape[1]
    first_logits: np.ndarray | None = None
    for _ in range(max_new_tokens):
        logits, past = decoder_step(sessions, embeds, total, past)
        if first_logits is None:
            first_logits = logits.copy()
        token = int(logits.argmax())
        ids.append(token)
        if token == eos:
            break
        embeds = embed(sessions, np.array([[token]], dtype=np.int64))
        total += 1
    assert first_logits is not None
    return Decoded(ids, first_logits, image_features)


def read_page(sessions: Sessions, inputs: dict[str, np.ndarray], max_new_tokens: int) -> Decoded:
    """Processor output (numpy) -> greedy token ids."""
    features = encode_page(sessions, inputs["pixel_values"], inputs["image_sizes"], inputs["content_sizes"])
    return greedy(sessions, features, inputs["input_ids"], max_new_tokens)


def preprocess(processor: AutoProcessor, image: Image.Image) -> dict[str, np.ndarray]:
    batch = processor(images=[image.convert("RGB")], text=PROMPT, return_tensors="pt", add_special_tokens=False)
    return {name: value.numpy() for name, value in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=3000)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    sessions = load_sessions(args.onnx)
    decoded = read_page(sessions, preprocess(processor, Image.open(args.image)), args.max_new_tokens)
    print(processor.decode(decoded.ids))


if __name__ == "__main__":
    main()
