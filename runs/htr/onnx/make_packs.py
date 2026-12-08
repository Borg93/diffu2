"""Smaller packs from the float32 graphs: float16, 8-bit and 4-bit weights (CPU; a few minutes each).

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/make_packs.py \
      --source /mnt/scratch/gabriel/htr/onnx_1207/fp32_web --root /mnt/scratch/gabriel/htr/onnx_1207 --pack fp16

--source is a float32 pack (vision_encoder / embed_tokens / decoder_model_merged .onnx + .onnx_data); the pack is
written to ROOT/<pack>. A part a pack shares with another pack is a symbolic link to it (make fp16 first, q8 before q8v, q4 before q4v);
onnxruntime follows such links, the onnx package refuses them (and hard links), so --source must hold real files.

  fp16      every graph float16 inside (weights and arithmetic); graph inputs and outputs stay float32 (Cast nodes
            at the edges), so a runner feeds and reads the same tensors as with float32
  q8        vision fp16; decoder MatMulNBits 8-bit (block 32, asymmetric); token table fp16
  q4        vision fp16; decoder MatMulNBits 4-bit, token table GatherBlockQuantized 4-bit (block 32, asymmetric)
  int8dyn   vision fp16; decoder and token table by onnxruntime's dynamic int8 quantization (MatMulInteger +
            DynamicQuantizeLinear: CPU operators)
  q8v       vision MatMulNBits 8-bit, decoder and token table as q8
  q4v       vision MatMulNBits 4-bit only (for the cosine check; decoder and token table as q4)
  fp16_g4   as fp16, with the vision graph of an export with --attention-heads-per-step 4 (--source)

In the MatMulNBits packs only weight matrices change; biases, LayerNorms and all arithmetic stay float32.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

GRAPHS = ("vision_encoder", "embed_tokens", "decoder_model_merged")


def save(model: onnx.ModelProto, path: Path) -> None:
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=path.name + "_data",
        size_threshold=1024,
    )
    (path.parent / (path.name + "_data")).chmod(0o644)
    onnx.checker.check_model(str(path))


def to_fp16(source: Path, target: Path) -> None:
    model = onnx.load(str(source), load_external_data=True)
    half = OnnxModel(convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True))
    half.topological_sort()  # the converter appends the Cast nodes of the inputs after their users
    save(half.model, target)


def to_nbits(source: Path, target: Path, bits: int) -> None:
    quantizer = MatMulNBitsQuantizer(
        str(source), bits=bits, block_size=32, is_symmetric=False, op_types_to_quantize=("MatMul", "Gather")
    )
    quantizer.process()
    save(quantizer.model.model, target)


def to_int8(source: Path, target: Path) -> None:
    quantize_dynamic(
        str(source),
        str(target),
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    save(onnx.load(str(target), load_external_data=True), target.with_name("regrouped_" + target.name))
    for leftover in target.parent.iterdir():  # quantize_dynamic writes one file a tensor; keep the regrouped pair
        if not leftover.name.startswith("regrouped_"):
            leftover.unlink()
    for kept in list(target.parent.iterdir()):
        model = onnx.load(str(kept), load_external_data=True) if kept.suffix == ".onnx" else None
        if model is not None:
            save(model, target)
    for leftover in target.parent.iterdir():
        if leftover.name.startswith("regrouped_"):
            leftover.unlink()


def link(pack: Path, graph: str, other: Path) -> None:
    for suffix in (".onnx", ".onnx_data"):
        os.symlink(os.path.relpath(other / (graph + suffix), pack), pack / (graph + suffix))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pack", required=True, choices=("fp16", "q8", "q4", "int8dyn", "q8v", "q4v", "fp16_g4"))
    args = parser.parse_args()
    pack = args.root / args.pack
    pack.mkdir(exist_ok=True)
    vision, embed, decoder = ((args.source / f"{graph}.onnx").resolve() for graph in GRAPHS)
    if args.pack == "fp16":
        for graph in (vision, embed, decoder):
            if not (pack / graph.name).is_file():
                to_fp16(graph, pack / graph.name)
        return
    if args.pack == "fp16_g4":
        # --source: an export with --attention-heads-per-step 4; only its vision graph is new, the rest is fp16's.
        to_fp16(vision, pack / vision.name)
        link(pack, "embed_tokens", args.root / "fp16")
        link(pack, "decoder_model_merged", args.root / "fp16")
        return
    if args.pack in ("q8", "q4", "int8dyn"):
        link(pack, "vision_encoder", args.root / "fp16")
    if args.pack in ("q8", "q4"):
        bits = int(args.pack[1])
        if bits == 4:
            to_nbits(embed, pack / embed.name, bits)
        else:  # onnxruntime 1.32's quantizer leaves Gather alone at 8 bits: the fp16 table instead
            link(pack, "embed_tokens", args.root / "fp16")
        to_nbits(decoder, pack / decoder.name, bits)
    elif args.pack == "int8dyn":
        for graph in (embed, decoder):
            work = pack / ("work_" + graph.stem)
            work.mkdir()
            to_int8(graph, work / graph.name)
            for made in work.iterdir():
                made.replace(pack / made.name)
            work.rmdir()
    else:
        bits = int(args.pack[1])
        to_nbits(vision, pack / vision.name, bits)
        link(pack, "embed_tokens", args.root / ("fp16" if bits == 8 else "q4"))
        link(pack, "decoder_model_merged", args.root / f"q{bits}")


if __name__ == "__main__":
    main()
