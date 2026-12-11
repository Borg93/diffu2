"""CURATION E99: cuDNN's attention (FlashInfer's `cudnn_batch_prefill_with_kv_cache`, vLLM's FLASHINFER encoder
backend) alone at the reader's encoder shape, in bf16 and in FP8, beside FlashAttention 2 and 4.

vLLM's RADIO encoder does not feed this backend (it never builds `sequence_lengths`, hence the AssertionError of our
first try), and vLLM refuses FP8 on capability 12.x ("cuDNN has no FP8 SDPA engine for SM 12x"). Before wiring
anything: does the kernel run on this card, is it right, is it faster? Inputs are laid out as vLLM's own layer lays
them out (MMEncoderAttention's helpers and vit_attn_wrappers.flashinfer_wrapper are called, not copied).

  CUDA_VISIBLE_DEVICES=0 /mnt/scratch/gabriel/envs/vllm_main/bin/python runs/htr/hub/encoder_cudnn.py
"""

import time

import numpy as np
import torch
from vllm.kernels.triton.qkv_padded_fp8_quant import quantize_fp8_pad_head_dim_triton
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.ops.vit_attn_wrappers import flashinfer_wrapper
from vllm.vllm_flash_attn import flash_attn_interface as fa

TOKENS, HEADS, HEAD_DIM = 11274, 16, 72
PADDED = 80  # head size padded to a multiple of 16 for cuDNN's FP8
dev = torch.device("cuda")
FLASHINFER = AttentionBackendEnum.FLASHINFER
_, FP8_MAX = get_fp8_min_max()
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "torch", torch.__version__,
      "cuDNN", torch.backends.cudnn.version())
workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)


def timed(fn, reps=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


for lengths in ([TOKENS], [TOKENS] * 2, [TOKENS] * 8, [11274, 9800, 11274, 7600, 11274, 10400, 8200, 11274]):
    pages, n = len(lengths), sum(lengths)
    # as a ViT block makes them: one (tokens, 3, heads, head size) buffer, q/k/v views into it
    qkv = torch.randn(n, 3, HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16)
    q, k, v = qkv.unbind(1)
    bounds = np.array([0, *np.cumsum(lengths)], dtype=np.int32)
    cu = torch.tensor(bounds, device=dev)
    scale = HEAD_DIM**-0.5
    longest = max(lengths)
    with torch.no_grad():  # float32 reference: the first 512 queries of the last page
        s = int(bounds[-2])
        qf, kf, vf = (x[s:].float().transpose(0, 1) for x in (q, k, v))
        ref = (torch.softmax(qf[:, :512] @ kf.transpose(1, 2) * scale, -1) @ vf).transpose(0, 1)

    def flash(version):
        return fa.flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=longest,
                                         max_seqlen_k=longest, dropout_p=0.0, causal=False, softmax_scale=scale,
                                         fa_version=version)

    max_seqlen = torch.tensor(MMEncoderAttention.compute_max_seqlen(FLASHINFER, bounds), dtype=torch.int32)
    seq_lens = MMEncoderAttention.maybe_compute_seq_lens(FLASHINFER, bounds, dev)
    cu_bf16 = MMEncoderAttention.maybe_recompute_cu_seqlens(FLASHINFER, bounds, HEADS * HEAD_DIM, 1, dev)
    cu_fp8 = MMEncoderAttention.maybe_recompute_cu_seqlens(FLASHINFER, bounds, HEADS * HEAD_DIM, 1, dev,
                                                           fp8_padded_hidden_size=HEADS * PADDED)

    def cudnn_bf16():
        return flashinfer_wrapper(q, k, v, scale, workspace, cu_seqlens=cu_bf16, max_seqlen=max_seqlen,
                                  sequence_lengths=seq_lens)

    scales = [(x.float().abs().max() / FP8_MAX).view(1, 1, 1, 1) for x in (q, k, v)]

    def cudnn_fp8():
        q8, k8, v8 = (quantize_fp8_pad_head_dim_triton(x, s) for x, s in zip((q, k, v), scales))  # 72 is no multiple of 16: the padding kernel
        out = flashinfer_wrapper(q8, k8, v8, scale, workspace, cu_seqlens=cu_fp8, max_seqlen=max_seqlen,
                                 sequence_lengths=seq_lens, q_scale=scales[0], k_scale=scales[1], v_scale=scales[2],
                                 o_data_type=torch.bfloat16)
        return out[..., :HEAD_DIM]

    label = f"{pages} page(s)" + ("" if len(set(lengths)) == 1 else " of unequal length")
    for name, fn in (("FlashAttention 2", lambda: flash(2)), ("FlashAttention 4", lambda: flash(4)),
                     ("cuDNN bf16", cudnn_bf16), ("cuDNN FP8 (with quantizing)", cudnn_fp8)):
        try:
            out = fn()
            err = (out[s:s + 512].float() - ref).abs().max().item()
            ms = timed(fn)
            print(f"{label} {name:28s} {ms:7.3f} ms a layer, {27 * ms / pages:6.1f} ms a page, max error {err:.4f}", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"{label} {name:28s} FAILED: {type(error).__name__}: {str(error)[:300]}", flush=True)
    del qkv, q, k, v
