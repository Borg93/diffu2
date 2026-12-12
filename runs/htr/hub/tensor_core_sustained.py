"""CURATION E99: how much of this card's tensor-core rate the encoder's kernels reach, sustained (15 s each, so the
300 W cap has set in), with the clock and power read from nvidia-smi during each. Rates in TFLOPS (bf16), and at
the end the same matrix products in FP8 (torch._scaled_mm, E4M3): the card's FP8 peak.

  CUDA_VISIBLE_DEVICES=0 <vllm env>/bin/python runs/htr/hub/tensor_core_sustained.py
"""

import subprocess
import time

import torch
import torch.nn.functional as F

from vllm.vllm_flash_attn import flash_attn_interface as fa

TOKENS, HEADS, D, WIDTH, MLP = 11274, 16, 72, 1152, 4304
dev = "cuda"
uuid = torch.cuda.get_device_properties(0).uuid


def sustained(name, fn, flops, seconds=15.0):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    calls, burst = 0, None
    while time.perf_counter() - start < seconds:
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        calls += 20
        if burst is None:
            burst = flops * calls / (time.perf_counter() - start) / 1e12
        if time.perf_counter() - start > seconds - 3 and calls % 200 == 0:
            pass
    rate = flops * calls / (time.perf_counter() - start) / 1e12
    q = subprocess.run(["nvidia-smi", "--query-gpu=uuid,power.draw,clocks.gr,temperature.gpu", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout
    state = next((line.split(", ", 1)[1] for line in q.split("\n") if str(uuid) in line), "?")
    print(f"{name:44s} first burst {burst:4.0f}, sustained {rate:4.0f} TFLOPS | {state}", flush=True)
    return rate


for dtype, label in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
    a = torch.randn(8192, 8192, device=dev, dtype=dtype)
    sustained(f"square product 8192 {label}", lambda a=a: a @ a, 2 * 8192**3)
a = torch.randn(16384, 16384, device=dev, dtype=torch.bfloat16)
sustained("square product 16384 bf16", lambda: a @ a, 2 * 16384**3)
del a
for pages in (1, 8):
    n = TOKENS * pages
    x = torch.randn(1, n, WIDTH, device=dev, dtype=torch.bfloat16)
    h = torch.randn(1, n, MLP, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(MLP, WIDTH, device=dev, dtype=torch.bfloat16)
    w2 = torch.randn(WIDTH, MLP, device=dev, dtype=torch.bfloat16)
    wq = torch.randn(3 * WIDTH, WIDTH, device=dev, dtype=torch.bfloat16)
    b1, b2, bq = (torch.randn(k, device=dev, dtype=torch.bfloat16) for k in (MLP, WIDTH, 3 * WIDTH))
    sustained(f"encoder MLP up (1152 -> 4304), {pages} page(s)", lambda: F.linear(x, w1, b1), 2 * n * WIDTH * MLP)
    sustained(f"encoder MLP down (4304 -> 1152), {pages} page(s)", lambda: F.linear(h, w2, b2), 2 * n * WIDTH * MLP)
    sustained(f"encoder qkv (1152 -> 3456), {pages} page(s)", lambda: F.linear(x, wq, bq), 2 * n * WIDTH * 3 * WIDTH)
    q, k, v = (torch.randn(n, HEADS, D, device=dev, dtype=torch.bfloat16) for _ in range(3))
    cu = torch.arange(0, n + 1, TOKENS, device=dev, dtype=torch.int32)
    for version, kw in ((2, {}), (4, {"num_splits": 1})):
        sustained(f"attention FlashAttention {version}, {pages} page(s)",
                  lambda version=version, kw=kw: fa.flash_attn_varlen_func(
                      q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=TOKENS, max_seqlen_k=TOKENS,
                      softmax_scale=D**-0.5, fa_version=version, **kw),
                  4 * pages * TOKENS * TOKENS * HEADS * D)
    del x, h, q, k, v

one = torch.tensor(1.0, device=dev)
n = 10240 * 8
for m, k, o, name in ((8192, 8192, 8192, "square product 8192"), (16384, 16384, 16384, "square product 16384"),
                      (n, WIDTH, MLP, "encoder MLP up, 8 pages"), (n, MLP, WIDTH, "encoder MLP down, 8 pages"),
                      (n, WIDTH, 3 * WIDTH, "encoder qkv, 8 pages")):
    a8 = (torch.randn(m, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
    b8 = (torch.randn(o, k, device=dev) * 0.5).to(torch.float8_e4m3fn).t()
    sustained(f"{name} FP8", lambda: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16),
              2 * m * k * o)
