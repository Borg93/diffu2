"""FlashAttention 4 for the image encoder on this card (compute capability 12.0, SM120). CURATION E99.

vLLM's gate allows FlashAttention 4 on capability 9.x to 11.x only, so on an RTX PRO 6000 Blackwell every attention
call falls back to FlashAttention 2. The FlashAttention 4 that vLLM bundles does carry a forward kernel for SM120
(vllm_flash_attn/cute/flash_fwd_sm120.py); it wants `num_splits=1`. Measured alone at the encoder's shape (16 heads of
72, 11,274 tokens a page, runs/htr/hub/encoder_kernels.py): 76 ms a page over 27 layers against 84 for
FlashAttention 2, the same output to bf16 rounding. Under load attention is 54 % of all GPU time.

Only the encoder's calls change: a flag is set while RadioVisionEncoder.forward runs, and the decoder and the draft
(paged KV cache) stay on FlashAttention 2.
"""


def register() -> None:
    from vllm.model_executor.models import radio
    from vllm.v1.attention.backends import fa_utils

    if getattr(radio, "_encoder_fa4", False):
        return
    radio._encoder_fa4 = True
    import logging
    import os
    import threading

    # ENC_FA4=2: one page a call. Packed pages (ENC_FA4=1) fault with the FlashAttention 4 code bundled in vLLM of
    # 29 Oct (illegal memory access); with FA4_CODE (fa4_kernel_code.py) or vLLM main they are safe and a little faster.
    PER_PAGE = os.environ.get("ENC_FA4") == "2"
    DEBUG = os.environ.get("ENC_FA4_DEBUG")  # a file to log every encoder call's arguments to

    inside = threading.local()  # the flag belongs to the thread that runs the encoder
    varlen = fa_utils.flash_attn_varlen_func
    logger = logging.getLogger("vllm.encoder_fa4")
    seen = {"encoder": 0, "other_thread": False}

    def encoder_aware_varlen(*args, **kwargs):
        # the encoder's calls carry no paged KV cache; the decoder's and the draft's do and stay as they are
        paged = kwargs.get("block_table") is not None or kwargs.get("seqused_k") is not None
        if getattr(inside, "encoder", False) and not paged and kwargs.get("fa_version") == 2:
            kwargs["fa_version"] = 4
            kwargs["num_splits"] = 1  # the SM120 forward takes one split only
            if not seen["encoder"]:
                logger.warning("encoder attention runs FlashAttention 4 (SM120 forward, one split)")
            seen["encoder"] += 1
            if DEBUG:  # with CUDA_LAUNCH_BLOCKING=1: the arguments of a call that faults are in the file
                import torch

                def describe(t):
                    if not torch.is_tensor(t):
                        return repr(t)
                    return (f"{tuple(t.shape)} {t.dtype} {t.device} strides={t.stride()} offset={t.storage_offset()} "
                            f"ptr={t.data_ptr():#x} storage={t.untyped_storage().nbytes()} contiguous={t.is_contiguous()}")

                with open(DEBUG, "a") as log:
                    log.write(f"{seen['encoder']} cu={kwargs['cu_seqlens_q'].tolist()} stream={torch.cuda.current_stream().cuda_stream:#x} "
                              f"grad={torch.is_grad_enabled()} inference={torch.is_inference_mode_enabled()}\n")
                    for i, t in enumerate(args):
                        log.write(f"    arg{i}: {describe(t)}\n")
                    for key, t in kwargs.items():
                        log.write(f"    {key}: {describe(t)}\n")
        elif getattr(inside, "encoder", False) and not seen["other_thread"]:
            seen["other_thread"] = True
            logger.warning("a FlashAttention call inside the encoder was left alone: paged=%s version=%s thread=%s",
                           paged, kwargs.get("fa_version"), threading.current_thread().name)
        if kwargs.get("fa_version") == 4 and PER_PAGE and kwargs["cu_seqlens_q"].numel() > 2:
            return per_page(*args, **kwargs)
        return varlen(*args, **kwargs)

    bounds_of = {}  # one encoder forward hands the same cu_seqlens tensor to its 27 layers: one host copy a forward
    one_page = {}

    def per_page(q, k, v, **kwargs):
        cu = kwargs.pop("cu_seqlens_q")
        kwargs.pop("cu_seqlens_k")
        out = kwargs.pop("out")
        key = (id(cu), cu.shape[0])
        if key not in bounds_of:
            bounds_of.clear()
            bounds_of[key] = cu.tolist()
        bounds = bounds_of[key]
        for start, end in zip(bounds, bounds[1:], strict=False):
            length = end - start
            if length not in one_page:
                one_page[length] = cu.new_tensor([0, length])
            kwargs["max_seqlen_q"] = kwargs["max_seqlen_k"] = length
            varlen(q[start:end], k[start:end], v[start:end], cu_seqlens_q=one_page[length],
                   cu_seqlens_k=one_page[length], out=out[start:end], **kwargs)
        return out

    fa_utils.flash_attn_varlen_func = encoder_aware_varlen  # vit_attn_wrappers looks the name up at each call
    forward = radio.RadioVisionEncoder.forward

    def encoder_forward(self, *args, **kwargs):
        inside.encoder = True
        try:
            return forward(self, *args, **kwargs)
        finally:
            inside.encoder = False

    radio.RadioVisionEncoder.forward = encoder_forward
