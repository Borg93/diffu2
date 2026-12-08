"""Greedy decoding of the reader's three ONNX graphs on onnxruntime (CPU), with the KV cache.

Run on one image (prints the decoded page):

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/run_onnx.py \
      --model /mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader \
      --onnx /mnt/scratch/gabriel/htr/onnx_1207/fp32 --image PAGE.jpg --max-new-tokens 300

Preprocessing and tokenization are the Hugging Face processor of the model folder. The loop is plain
greedy by default (argmax only). With --published it decodes as the published scores do (Rule PUBLISHED:
the checkpoint's repetition_penalty 1.1 and forced </s> at the length limit, plus no_repeat_ngram_size 10).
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
SOURCE_GRID = 128
LAYERS = 10
KV_HEADS = 8
HEAD_DIM = 64
EOS = 2


class Sessions(NamedTuple):
    vision: ort.InferenceSession | None
    embed: ort.InferenceSession
    decoder: ort.InferenceSession


class Decoded(NamedTuple):
    ids: list[int]  # prompt + generated, like model.generate
    first_logits: np.ndarray  # [vocab], logits of the first generated position
    image_features: np.ndarray  # [1, prefix, 1024]


def load_sessions(folder: Path, threads: int | None = None, vision: bool = True) -> Sessions:
    """The pack's three sessions; ``vision=False`` leaves the vision encoder out (cached prefix embeddings)."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads or int(os.environ.get("OMP_NUM_THREADS", "16"))
    providers = ["CPUExecutionProvider"]

    def load(name: str) -> ort.InferenceSession:
        return ort.InferenceSession(str(folder / name), sess_options=options, providers=providers)

    encoder = load("vision_encoder.onnx") if vision else None
    return Sessions(encoder, load("embed_tokens.onnx"), load("decoder_model_merged.onnx"))


def antialias_weights(source: int, target: int) -> np.ndarray:
    """[target, source] weights of torch's bilinear interpolate(antialias=True, align_corners=False) on one axis."""
    scale = source / target
    support = max(scale, 1.0)
    weights = np.zeros((target, source), dtype=np.float64)
    for index in range(target):
        center = scale * (index + 0.5)
        low = max(0, int(center - support + 0.5))
        high = min(source, int(center + support + 0.5))
        taps = np.arange(low, high)
        values = np.clip(1.0 - np.abs((taps - center + 0.5) / support), 0.0, None)
        weights[index, low:high] = values / values.sum()
    return weights


def sample_weights(patches: int, content: int, content_patches: int) -> np.ndarray:
    """[patches, content_patches] weights of grid_sample(bilinear, border, align_corners=False) at the patch centres.

    The centres are those of hf_prefix_geometry._normalized_2d_position_pages, in float32 as there.
    """
    starts = np.arange(patches, dtype=np.float32) * np.float32(PATCH)
    extents = np.clip(np.float32(content) - starts, np.float32(0.0), np.float32(PATCH))
    normalized = np.minimum(starts + np.float32(0.5) * extents, np.float32(content)) / np.float32(content)
    grid = np.float32(2.0) * normalized - np.float32(1.0)
    position = ((grid + np.float32(1.0)) * np.float32(content_patches) - np.float32(1.0)) / np.float32(2.0)
    position = np.clip(position, np.float32(0.0), np.float32(content_patches - 1))
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, content_patches - 1)
    fraction = (position - low.astype(np.float32)).astype(np.float64)
    weights = np.zeros((patches, content_patches), dtype=np.float64)
    rows = np.arange(patches)
    np.add.at(weights, (rows, low), 1.0 - fraction)
    np.add.at(weights, (rows, high), fraction)
    return weights


def position_weights(patches: int, content: int) -> np.ndarray:
    """[patches, 128]: one axis of the content-normalized position resampling as a matrix on the 128 x 128 grid.

    positions[r, c] = sum_ij wy[r, i] * wx[c, j] * pos_embed[i, j]: the antialiased resize to the content's patch
    grid and the bilinear sampling at the patch centres are both separable and linear.
    """
    content_patches = (content + PATCH - 1) // PATCH
    combined = sample_weights(patches, content, content_patches) @ antialias_weights(SOURCE_GRID, content_patches)
    return combined.astype(np.float32)


def encode_page(
    sessions: Sessions, pixel_values: np.ndarray, image_sizes: np.ndarray, content_sizes: np.ndarray
) -> np.ndarray:
    """Packed patches [N, 768] of one page -> prefix embeddings [1, N/4 + 1, 1024].

    A vision graph with inputs pos_wy / pos_wx (the WebGPU-shaped one) gets the position resampling from here;
    one with content_sizes does it inside the graph.
    """
    if len(image_sizes) != 1:
        raise ValueError("one page per call")
    height, width = (int(v) for v in image_sizes[0])
    content_height, content_width = (int(v) for v in content_sizes[0])
    if min(content_height, content_width) <= PATCH:
        raise ValueError("content of at most 16 px on a side: the single-patch position branch is not exported")
    rows, cols = height // PATCH, width // PATCH
    feeds = {"pixel_values": pixel_values.reshape(rows, cols, 768).astype(np.float32)}
    if "pos_wy" in {node.name for node in sessions.vision.get_inputs()}:
        feeds["pos_wy"] = position_weights(rows, content_height)
        feeds["pos_wx"] = position_weights(cols, content_width)
    else:
        feeds["content_sizes"] = content_sizes.astype(np.int64)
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


class Rule(NamedTuple):
    """What is added to argmax; the defaults are plain greedy."""

    repetition_penalty: float = 1.0
    no_repeat_ngram: int = 0
    forced_eos: bool = False  # the last token allowed by max_new_tokens is </s>, as generate forces it


PLAIN = Rule()
# The rule of the published scores (runs/htr/rlvr/eval_read.py, hf_norepeat10): the checkpoint's generation config
# (repetition_penalty 1.1, forced_eos_token_id 2) and no_repeat_ngram_size 10; max_new_tokens 4000 there.
PUBLISHED = Rule(repetition_penalty=1.1, no_repeat_ngram=10, forced_eos=True)


def apply_rule(
    logits: np.ndarray, ids: list[int], followers: dict[tuple[int, ...], set[int]], rule: Rule
) -> np.ndarray:
    """Transformers' RepetitionPenaltyLogitsProcessor, then NoRepeatNGramLogitsProcessor, over prompt + generated."""
    if rule.repetition_penalty == 1.0 and not rule.no_repeat_ngram:
        return logits
    scores = logits.copy()
    if rule.repetition_penalty != 1.0:
        seen = np.unique(np.asarray(ids, dtype=np.int64))
        picked = scores[seen]
        scores[seen] = np.where(picked < 0, picked * rule.repetition_penalty, picked / rule.repetition_penalty)
    size = rule.no_repeat_ngram
    if size and len(ids) + 1 >= size:
        banned = followers.get(tuple(ids[len(ids) + 1 - size :]))
        if banned:
            scores[list(banned)] = -np.inf
    return scores


def remember(ids: list[int], followers: dict[tuple[int, ...], set[int]], size: int) -> None:
    """Record the n-gram that the last token of ``ids`` completed."""
    if size and len(ids) >= size:
        followers.setdefault(tuple(ids[-size:-1]), set()).add(ids[-1])


def greedy(
    sessions: Sessions,
    image_features: np.ndarray,
    input_ids: np.ndarray,
    max_new_tokens: int,
    eos: int = EOS,
    rule: Rule = PLAIN,
) -> Decoded:
    """Argmax decoding under ``rule``; stops after the end token or at max_new_tokens."""
    empty = np.zeros((1, KV_HEADS, 0, HEAD_DIM), dtype=np.float32)
    past = [ort.OrtValue.ortvalue_from_numpy(empty) for _ in range(2 * LAYERS)]
    ids: list[int] = []
    followers: dict[tuple[int, ...], set[int]] = {}
    for value in input_ids[0]:
        ids.append(int(value))
        remember(ids, followers, rule.no_repeat_ngram)
    embeds = np.concatenate((image_features, embed(sessions, input_ids)), axis=1)
    total = embeds.shape[1]
    first_logits: np.ndarray | None = None
    for step in range(max_new_tokens):
        logits, past = decoder_step(sessions, embeds, total, past)
        if first_logits is None:
            first_logits = logits.copy()
        if rule.forced_eos and step == max_new_tokens - 1:
            token = eos
        else:
            token = int(apply_rule(logits, ids, followers, rule).argmax())
        ids.append(token)
        remember(ids, followers, rule.no_repeat_ngram)
        if token == eos:
            break
        embeds = embed(sessions, np.array([[token]], dtype=np.int64))
        total += 1
    assert first_logits is not None
    return Decoded(ids, first_logits, image_features)


def read_page(sessions: Sessions, inputs: dict[str, np.ndarray], max_new_tokens: int, rule: Rule = PLAIN) -> Decoded:
    """Processor output (numpy) -> greedy token ids."""
    features = encode_page(sessions, inputs["pixel_values"], inputs["image_sizes"], inputs["content_sizes"])
    return greedy(sessions, features, inputs["input_ids"], max_new_tokens, rule=rule)


def preprocess(processor: AutoProcessor, image: Image.Image) -> dict[str, np.ndarray]:
    batch = processor(images=[image.convert("RGB")], text=PROMPT, return_tensors="pt", add_special_tokens=False)
    return {name: value.numpy() for name, value in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=3000)
    parser.add_argument("--published", action="store_true", help="penalty 1.1, no 10-gram twice, forced </s>")
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    sessions = load_sessions(args.onnx)
    rule = PUBLISHED if args.published else PLAIN
    decoded = read_page(sessions, preprocess(processor, Image.open(args.image)), args.max_new_tokens, rule)
    print(processor.decode(decoded.ids))


if __name__ == "__main__":
    main()
