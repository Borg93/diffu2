"""SGLang's fused RMSNorm kernels of the MOSS-Image DiT compiled once, not once a page size
(``DIFFU_SGLANG_COMPILE_NORMS_ONCE``).

SGLang's MOSS-Image DiT runs its RMSNorms through three fused Triton kernels (the norm alone, the norm with the
modulation, the norm with RoPE; ``rmsnorm_cast_before_weight_bitexact.py``). Each takes the number of rows it
normalizes as a compile-time constant (``M: tl.constexpr``; the modulated one also the sequence length, ``SEQ``), and
the rows are the page's tokens: a page whose prompt length or size the server's kernel cache has not seen compiles
them anew in its first step. Measured 3 Dec 2026 on an RTX PRO 6000 Blackwell: 7 kernels, that step 3.3 s for 1.25 s,
the page 63.6 s for 61.1 s. A labelled run's pages have ever new prompt lengths, so nearly every page pays it.

Nothing of the kernels' arithmetic depends on those two numbers: ``M`` only masks the rows a program may load and
store, ``SEQ`` only finds a token's modulation row. Passed when the kernel is launched, as its tensors are, one
compiled kernel serves every page. :func:`compile_norms_once` puts such twins in the place of SGLang's three: the same
Python functions (nothing is copied), jitted again with those arguments not constants. SGLang's own gate still
compares each kernel's first result in a process with its torch arithmetic, and runs the torch arithmetic from then
on if a bit differs.

- ``1`` (default): the twins.
- ``0``: SGLang's kernels as it ships them.

Leaving the kernels out (SGLang's torch arithmetic in their place) draws the same bytes at 2.52 s a step for 2.09 s,
72 s a page for 60.4 s (measured the same day): not offered.
"""

from __future__ import annotations

import os
import types

import triton
from sglang.kernels.ops.diffusion.norm import rmsnorm_cast_before_weight_bitexact as sglang_norms

COMPILE_ONCE_ENV = "DIFFU_SGLANG_COMPILE_NORMS_ONCE"
COMPILE_ONCE_DEFAULT = "1"
# SGLang's kernels and their arguments that follow a page's number of tokens
ROW_ARGUMENTS = {
    "_ordered_norm_kernel": ("M",),
    "_norm_modulate_kernel": ("M", "SEQ"),
    "_norm_rope_kernel": ("M",),
}
TWIN_MARK = "diffu_launch_time_arguments"


def norms_compiled_once() -> bool:
    """Whether ``DIFFU_SGLANG_COMPILE_NORMS_ONCE`` asks for the twins (unset or empty: the default, yes).

    Raises:
        ValueError: If it is neither ``0`` nor ``1``.
    """
    value = os.environ.get(COMPILE_ONCE_ENV, "").strip() or COMPILE_ONCE_DEFAULT
    if value not in ("0", "1"):
        raise ValueError(
            f"{COMPILE_ONCE_ENV}={value!r}: 1 compiles SGLang's norm kernels once for every page size, 0 leaves them "
            "as SGLang ships them (compiled once a page size)"
        )
    return value == "1"


def _twin(kernel: object, launch_time: tuple[str, ...]) -> object:
    """``kernel`` (a Triton ``JITFunction``) jitted again from the same Python function, with the arguments
    ``launch_time`` passed when it is launched instead of compiled in as constants.

    Raises:
        RuntimeError: If the kernel is not a jitted function with these arguments as compile-time constants.
    """
    function = getattr(kernel, "fn", None)
    annotations = getattr(function, "__annotations__", {})
    constants = [name for name in launch_time if "constexpr" in str(annotations.get(name, ""))]
    if not isinstance(function, types.FunctionType) or constants != list(launch_time):
        raise RuntimeError(f"not a Triton kernel with {', '.join(launch_time)} as compile-time constants")
    twin = types.FunctionType(
        function.__code__, function.__globals__, function.__name__, function.__defaults__, function.__closure__
    )
    twin.__kwdefaults__ = function.__kwdefaults__
    twin.__module__ = function.__module__
    twin.__qualname__ = function.__qualname__
    twin.__doc__ = function.__doc__
    twin.__annotations__ = {name: kind for name, kind in annotations.items() if name not in launch_time}
    jitted = triton.jit(do_not_specialize=list(launch_time))(twin)  # never a kernel of its own for one value
    setattr(jitted, TWIN_MARK, launch_time)
    return jitted


def compile_norms_once() -> bool:
    """Puts the twins in the place of SGLang's three row-compiled norm kernels in this process, unless
    ``DIFFU_SGLANG_COMPILE_NORMS_ONCE=0``; returns whether the twins are in place. Doing it again changes nothing.

    Raises:
        ValueError: If ``DIFFU_SGLANG_COMPILE_NORMS_ONCE`` is neither ``0`` nor ``1``.
        RuntimeError: If this SGLang's kernels are not the ones this was written for (sglang 0.5.23): the message
            names the kernel and the setting that runs SGLang's own.
    """
    if not norms_compiled_once():
        return False
    for name, launch_time in ROW_ARGUMENTS.items():
        kernel = getattr(sglang_norms, name, None)
        if getattr(kernel, TWIN_MARK, None) == launch_time:
            continue
        try:
            setattr(sglang_norms, name, _twin(kernel, launch_time))
        except RuntimeError as error:
            raise RuntimeError(
                f"{sglang_norms.__name__}.{name} of this SGLang is {error}: {COMPILE_ONCE_ENV}=0 runs SGLang's "
                "kernels as it ships them (each page size compiles its own)"
            ) from error
    return True
