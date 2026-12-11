"""CURATION E99: the image encoder's two kernels alone, at the reader's exact shapes, against this card's measured peak.

The encoder (C-RADIOv4 SO400M: 27 layers, width 1152, 16 heads of 72, MLP 4304) spends its time in attention and in
matrix products. This times each attention kernel vLLM carries (FlashAttention 2 and 4, PyTorch's) on one page's
11,274 tokens and on packed pages, checks their outputs against a float32 reference, and times the layer's matrix
products beside a large square product (the card's practical bf16 peak).

  CUDA_VISIBLE_DEVICES=0 packages/htr_train/envs/vllm/.venv/bin/python runs/htr/hub/encoder_kernels.py
"""

import time

import torch
import torch.nn.functional as F
from vllm.vllm_flash_attn import flash_attn_interface as fa

TOKENS, HEADS, HEAD_DIM, WIDTH, MLP, LAYERS = 11274, 16, 72, 1152, 4304, 27
dev = torch.device("cuda")
SPLITS = {4: {"num_splits": 1}}  # FlashAttention 4 on SM120 takes one split only
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "torch", torch.__version__)
print("FA4 gate:", fa._is_fa4_supported())


def timed(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


def attention_flops(lengths):
    return sum(4 * n * n * HEADS * HEAD_DIM for n in lengths)


print("\n== matrix products (bf16)")
a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
ms = timed(lambda: a @ a, reps=10)
print(f"square 8192: {ms:.2f} ms = {2 * 8192**3 / ms / 1e9:.0f} TFLOPS")
ah = a.half()
ms = timed(lambda: ah @ ah, reps=10)
print(f"square 8192 fp16: {ms:.2f} ms = {2 * 8192**3 / ms / 1e9:.0f} TFLOPS")
del a, ah
total = 0.0
for pages in (1, 2, 8):
    n = TOKENS * pages
    row = []
    for name, i, o in (("qkv", WIDTH, 3 * WIDTH), ("proj", WIDTH, WIDTH), ("fc1", WIDTH, MLP), ("fc2", MLP, WIDTH)):
        x = torch.randn(1, n, i, device=dev, dtype=torch.bfloat16)
        w = torch.randn(o, i, device=dev, dtype=torch.bfloat16)
        b = torch.randn(o, device=dev, dtype=torch.bfloat16)
        ms = timed(lambda x=x, w=w, b=b: F.linear(x, w, b))
        row.append((name, ms, 2 * n * i * o / ms / 1e9))
    layer = sum(ms for _, ms, _ in row)
    print(f"{pages} page(s): " + ", ".join(f"{k} {ms:.3f} ms ({t:.0f} TFLOPS)" for k, ms, t in row)
          + f" | layer {layer:.2f} ms, 27 layers {27 * layer / pages:.1f} ms a page")

print("\n== attention (bf16), ms a layer and a page over 27 layers")
for pages in (1, 2, 8):
    lengths = [TOKENS] * pages
    n = sum(lengths)
    q, k, v = (torch.randn(n, HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16) for _ in range(3))
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=dev, dtype=torch.int32)
    scale = HEAD_DIM**-0.5
    results = {}

    def flash(version, q=q, k=k, v=v, cu=cu):
        return fa.flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=TOKENS,
                                         max_seqlen_k=TOKENS, dropout_p=0.0, causal=False, softmax_scale=scale, **SPLITS.get(version, {}),
                                         fa_version=version)

    def sdpa(q=q, k=k, v=v):
        shape = (pages, TOKENS, HEADS, HEAD_DIM)
        return F.scaled_dot_product_attention(q.view(shape).transpose(1, 2), k.view(shape).transpose(1, 2),
                                              v.view(shape).transpose(1, 2)).transpose(1, 2).reshape(n, HEADS, HEAD_DIM)

    # float32 reference on the first 512 queries of the first page
    with torch.no_grad():
        qf, kf, vf = q[:512].float().transpose(0, 1), k[:TOKENS].float().transpose(0, 1), v[:TOKENS].float().transpose(0, 1)
        ref = (torch.softmax(qf @ kf.transpose(1, 2) * scale, -1) @ vf).transpose(0, 1)
    for name, fn in (("FlashAttention 2", lambda: flash(2)), ("FlashAttention 4", lambda: flash(4)), ("PyTorch SDPA", sdpa)):
        try:
            out = fn()
            err = (out[:512].float() - ref).abs().max().item()
            ms = timed(fn, reps=20)
            results[name] = ms
            print(f"{pages} page(s) {name:17s} {ms:7.3f} ms a layer, {27 * ms / pages:6.1f} ms a page, "
                  f"{attention_flops(lengths) / ms / 1e9:4.0f} TFLOPS, max error to float32 {err:.4f}")
        except Exception as error:  # noqa: BLE001
            print(f"{pages} page(s) {name:17s} FAILED: {type(error).__name__}: {str(error)[:200]}")
    del q, k, v
