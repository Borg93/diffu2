"""Seconds and peak memory of one pack's vision encoder on one page size (a fresh process per measurement).

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/vision_memory.py \
      --onnx /mnt/scratch/gabriel/htr/onnx_1207/fp32_web --height 2048 --width 1664

The page is noise of the given size (a multiple of 16 high and of 64 wide); only time and memory are measured.
Peak memory is the process's peak resident set on the CPU provider: weights + the largest intermediates.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from run_onnx import Sessions, encode_page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--width", type=int, default=1664)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    vision = ort.InferenceSession(str(args.onnx / "vision_encoder.onnx"), options, providers=["CPUExecutionProvider"])
    loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    patches = np.random.default_rng(0).standard_normal((args.height // 16 * (args.width // 16), 768), dtype=np.float32)
    size = np.array([[args.height, args.width]], dtype=np.int64)
    started = time.perf_counter()
    features = encode_page(Sessions(vision, None, None), patches, size, size)
    seconds = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(
        json.dumps(
            {
                "pack": args.onnx.name,
                "page_hw": [args.height, args.width],
                "prefix": int(features.shape[1]),
                "seconds": round(seconds, 1),
                "loaded_gb": round(loaded, 2),
                "peak_gb": round(peak, 2),
            }
        )
    )


if __name__ == "__main__":
    main()
