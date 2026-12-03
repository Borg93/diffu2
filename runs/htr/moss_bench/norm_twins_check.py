"""SGLang's three row-compiled norm kernels against their compile-once twins (diffu_sglang_moss.norms), on a GPU.

For each kernel and a list of shapes (rows that fill the kernel's blocks and rows that do not, one sample and
several): the twin's result, SGLang's kernel's and SGLang's torch arithmetic, bit for bit; how many kernels each of
the two compiled; and the time of a launch at a page's size. Run in SGLang's environment with the plugin installed,
with an empty HOME so that every kernel is compiled here and counted:

    HOME=<an empty folder> CUDA_VISIBLE_DEVICES=2 python norm_twins_check.py

Prints one JSON line; ends 1 if a bit differs.
"""

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import torch
from sglang.kernels.ops.diffusion.norm import rmsnorm_cast_before_weight_bitexact as sglang_norms
from sglang.multimodal_gen.runtime.models.dits import moss_image

from diffu_sglang_moss import norms

HEADS, WIDE, NARROW = 24, 3072, 128
# (samples, tokens): rows that are and are not multiples of the kernels' blocks (4 and 16), several samples, a page
SHAPES = [(1, 16), (1, 17), (1, 18), (1, 19), (3, 7), (2, 1001), (1, 4099), (1, 14873), (2, 14873), (1, 15206)]
PAGE = (2, 14873)  # two guidance passes of about a 2 MP page with its sample and prompt
LAUNCHES = 200


class Case(NamedTuple):
    """One kernel on one shape: SGLang's fused op (whichever kernels are in place) and its torch arithmetic."""

    kernel: str
    shape: str
    fused: Callable[[], torch.Tensor]
    native: Callable[[], torch.Tensor]


def bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def values(generator: torch.Generator, *shape: int) -> torch.Tensor:
    """Tokens ``[..., width]`` in bfloat16, of mixed sizes: most rows near 1, one in twenty a thousand times larger
    or smaller, the first row zero."""
    x = torch.randn(*shape, generator=generator, device="cuda", dtype=torch.float32)
    pick = torch.rand((*shape[:-1], 1), generator=generator, device="cuda")
    size = torch.where(pick < 0.05, 1e3, torch.where(pick > 0.95, 1e-3, 1.0))
    x = x * size
    x.view(-1, shape[-1])[0] = 0
    return x.to(torch.bfloat16).contiguous()


def around(generator: torch.Generator, centre: float, spread: float, *shape: int) -> torch.Tensor:
    """bfloat16 values normally spread around ``centre``: a norm's weight, a modulation's scale and shift."""
    x = torch.randn(*shape, generator=generator, device="cuda", dtype=torch.float32) * spread + centre
    return x.to(torch.bfloat16).contiguous()


def within_one(generator: torch.Generator, *shape: int) -> torch.Tensor:
    """bfloat16 values in [-1, 1]: a rotary table's sines and cosines."""
    x = torch.rand(*shape, generator=generator, device="cuda", dtype=torch.float32) * 2 - 1
    return x.to(torch.bfloat16).contiguous()


def cases(generator: torch.Generator) -> list[Case]:
    made = []
    for samples, tokens in SHAPES:
        wide = moss_image._RMSNorm(WIDE).to("cuda", torch.bfloat16)
        narrow = moss_image._RMSNorm(NARROW).to("cuda", torch.bfloat16)
        with torch.no_grad():
            wide.weight.copy_(around(generator, 1.0, 0.5, WIDE))
            narrow.weight.copy_(around(generator, 1.0, 0.5, NARROW))
        x = values(generator, samples, tokens, WIDE)
        scale, shift = around(generator, 0.0, 0.5, samples, WIDE), around(generator, 0.0, 0.5, samples, WIDE)
        q = values(generator, samples, tokens, HEADS, NARROW)
        rope = (within_one(generator, samples, tokens, NARROW), within_one(generator, samples, tokens, NARROW))
        sin, cos = (part.flatten(0, 1).contiguous() for part in rope)
        made += [
            Case(
                "_ordered_norm_kernel",
                f"{samples}x{tokens}x{WIDE}",
                lambda x=x, wide=wide: sglang_norms.rmsnorm_cast_before_weight_bitexact(x, wide.weight),
                lambda x=x, wide=wide: wide.forward_native(x),
            ),
            Case(
                "_ordered_norm_kernel",
                f"{samples}x{tokens}x{HEADS}x{NARROW}",
                lambda q=q, narrow=narrow: sglang_norms.rmsnorm_cast_before_weight_bitexact(q, narrow.weight),
                lambda q=q, narrow=narrow: narrow.forward_native(q),
            ),
            Case(
                "_norm_modulate_kernel",
                f"{samples}x{tokens}x{WIDE}",
                lambda x=x, wide=wide, scale=scale, shift=shift: (
                    sglang_norms.rmsnorm_cast_before_weight_modulate_bitexact(x, wide.weight, scale, shift)
                ),
                lambda x=x, wide=wide, scale=scale, shift=shift: (
                    wide.forward_native(x) * (1 + scale[:, None]) + shift[:, None]
                ),
            ),
            Case(
                "_norm_rope_kernel",
                f"{samples}x{tokens}x{HEADS}x{NARROW}",
                lambda q=q, narrow=narrow, cos=cos, sin=sin: sglang_norms.rmsnorm_cast_before_weight_rope_bitexact(
                    q, narrow.weight, cos, sin
                ),
                lambda q=q, narrow=narrow, rope=rope: moss_image._rotate_native(narrow.forward_native(q), rope),
            ),
        ]
    return made


def compiled() -> int:
    return len(list(Path.home().rglob("*.cubin")))


def launch_microseconds(fused: Callable[[], torch.Tensor]) -> float:
    for _ in range(10):
        fused()
    torch.cuda.synchronize()
    began = time.perf_counter()
    for _ in range(LAUNCHES):
        fused()
    torch.cuda.synchronize()
    return round((time.perf_counter() - began) / LAUNCHES * 1e6, 1)


def main() -> None:
    torch.set_grad_enabled(False)  # as the server's denoising runs
    sglang_kernels = {name: getattr(sglang_norms, name) for name in norms.ROW_ARGUMENTS}
    assert norms.compile_norms_once(), f"{norms.COMPILE_ONCE_ENV} must not be 0 here"
    twins = {name: getattr(sglang_norms, name) for name in norms.ROW_ARGUMENTS}

    def use(kernels: dict[str, object]) -> None:
        for name, kernel in kernels.items():
            setattr(sglang_norms, name, kernel)

    made = cases(torch.Generator("cuda").manual_seed(3))
    differ: list[str] = []
    timings: dict[str, dict[str, float]] = {}
    report: dict[str, object] = {"cases": len(made), "differ": differ, "launch_microseconds": timings}
    before = compiled()
    use(sglang_kernels)
    began = time.perf_counter()
    theirs = [case.fused() for case in made]
    torch.cuda.synchronize()
    report["sglang_kernels_compiled"] = compiled() - before
    report["sglang_seconds"] = round(time.perf_counter() - began, 1)
    before = compiled()
    use(twins)
    began = time.perf_counter()
    ours = [case.fused() for case in made]
    torch.cuda.synchronize()
    report["twins_compiled"] = compiled() - before
    report["twins_seconds"] = round(time.perf_counter() - began, 1)
    for case, their, our in zip(made, theirs, ours, strict=True):
        native = case.native()
        if not torch.equal(bits(our), bits(their)):
            differ.append(f"{case.kernel} {case.shape}: the twin and SGLang's kernel")
        if not torch.equal(bits(our), bits(native)):
            differ.append(f"{case.kernel} {case.shape}: the twin and SGLang's torch arithmetic")
    page = f"{PAGE[0]}x{PAGE[1]}x"
    for case in made:
        if not case.shape.startswith(page):
            continue
        timed = {}
        rounds = (("sglang", sglang_kernels), ("twin", twins), ("sglang_again", sglang_kernels), ("twin_again", twins))
        for label, kernels in rounds:
            use(kernels)
            timed[label] = launch_microseconds(case.fused)
        timings[f"{case.kernel} {case.shape}"] = timed
    use(twins)
    print(json.dumps(report))
    sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
