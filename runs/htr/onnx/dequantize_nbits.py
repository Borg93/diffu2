"""A float32 twin of a graph with 8-bit MatMulNBits, for measuring its accuracy on a CPU (not for shipping).

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/dequantize_nbits.py \
      /mnt/scratch/gabriel/htr/onnx_1207/q8/decoder_model_merged.onnx OUT_DIR/decoder_model_merged.onnx

onnxruntime 1.32's CPU kernel for 8-bit MatMulNBits is slow (0.66 s a token for our decoder, against 0.05 s in
float32). Each MatMulNBits node is replaced by a MatMul whose weight is the node's own dequantized weight,
W[n, k] = (B[n, k] - zero_point[n, block(k)]) * scale[n, block(k)], which is what the operator computes; the twin
then gives the quantized pack's answers at float32 speed. Check the twin against the real graph before using it
(first-step logits; pack_cosine.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def dequantized(node: onnx.NodeProto, tensors: dict[str, np.ndarray]) -> np.ndarray:
    """The [K, N] float32 weight a MatMulNBits node stands for (8 bits only)."""
    attributes = {a.name: a.i for a in node.attribute}
    if attributes["bits"] != 8:
        raise ValueError("only 8-bit MatMulNBits")
    rows, columns, block = attributes["N"], attributes["K"], attributes["block_size"]
    blocks = (columns + block - 1) // block
    packed = tensors[node.input[1]].reshape(rows, blocks * block).astype(np.float32)
    scales = tensors[node.input[2]].reshape(rows, blocks).astype(np.float32)
    if len(node.input) > 3 and node.input[3]:
        zeros = tensors[node.input[3]].reshape(rows, blocks).astype(np.float32)
    else:
        zeros = np.full((rows, blocks), 128.0, dtype=np.float32)
    weight = (packed - np.repeat(zeros, block, axis=1)) * np.repeat(scales, block, axis=1)
    return np.ascontiguousarray(weight[:, :columns].T)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    model = onnx.load(str(args.source.resolve()), load_external_data=True)
    tensors = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    used: set[str] = set()
    nodes = []
    for node in model.graph.node:
        if node.op_type != "MatMulNBits":
            nodes.append(node)
            continue
        name = node.output[0] + "_dequantized"
        model.graph.initializer.append(numpy_helper.from_array(dequantized(node, tensors), name))
        used.update(node.input[1:])
        nodes.append(helper.make_node("MatMul", [node.input[0], name], list(node.output), name=node.name))
    kept = [t for t in model.graph.initializer if t.name not in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    args.target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(
        model,
        str(args.target),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=args.target.name + "_data",
        size_threshold=1024,
    )


if __name__ == "__main__":
    main()
