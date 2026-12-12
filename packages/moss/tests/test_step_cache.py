"""The step cache with compiled blocks (diffu_moss.step_cache) on CPU with conftest's tiny MOSS, drawn as the benchmark
draws (diffu_moss.bench_inference: prepare_inference, then the pipeline's own denoising loop, two passes of guidance a
step, the unconditional one skipping block 1 of 3): with ``compile_blocks`` each block's own forward is compiled
beneath MagCache's hooks, in one graph and without a break, and draws as the eager blocks do under the same cache.
(The first-block cache's bounds were tested here until it was removed on 12 Dec 2026.)"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch._dynamo.utils import counters

from diffu_moss.bench_inference import BenchSettings, draw, load
from diffu_moss.inference import MossInference
from diffu_moss.step_cache import MagCache

CPU = torch.device("cpu")
STEPS = 8
CACHE = MagCache(mag_ratios=(1.0,) * STEPS, retention_ratio=0.0)  # skips some steps of each pass


def _settings(model: Path) -> BenchSettings:
    """A 64 x 32 page of ``STEPS`` steps from noise seed 0."""
    return BenchSettings(model=model, device="cpu", size=(64, 32), prompt="A handwritten page.", steps=STEPS, seed=0)


def test_magcache_with_compile_blocks_compiles_each_blocks_forward_beneath_its_hooks_drawing_as_eagerly(
    tiny_moss: Path,
) -> None:
    settings = _settings(tiny_moss)
    eager_drawn = draw(load(tiny_moss, MossInference(cache=CACHE), CPU, steps=STEPS), settings)
    torch._dynamo.reset()
    counters.clear()
    compiled = load(tiny_moss, MossInference(cache=CACHE, compile_blocks=True), CPU, steps=STEPS)

    compiled_drawn = draw(compiled, settings)

    assert counters["stats"]["unique_graphs"] == 1  # one whole graph for every block, the hooks outside it
    assert not counters["graph_break"]
    cosine = nn.functional.cosine_similarity(compiled_drawn.latents.flatten(), eager_drawn.latents.flatten(), dim=0)
    assert cosine.item() > 0.999  # bfloat16 blocks: compiled, they round otherwise
