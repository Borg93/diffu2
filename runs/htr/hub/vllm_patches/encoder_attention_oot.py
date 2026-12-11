"""The image encoder's attention on an SM120 card (RTX PRO 6000 Blackwell), as one registered subclass of vLLM's
MMEncoderAttention (docs/design/custom_op.md: `CustomOp.register_oot`). CURATION E99, ENC_FA4=4. For vLLM from
11 Dec 2026 (81444e56e); replaces no function of vLLM's.

Two things vLLM does not do for this model on this card:

1. FlashAttention 4. fa_utils.get_flash_attn_version picks it on capability 10.x only; the SM120 forward kernel is in
   the bundle. The layer's `_fa_version` (read by `_forward_fa` only) is set to 4.

2. cuDNN's attention (`--mm-encoder-attn-backend FLASHINFER`), which is what FP8 encoder attention runs on
   (`--mm-encoder-attn-dtype fp8`, docs/features/quantization/fp8_vit_attn.md). The RADIO encoder hands its layers
   page boundaries in tokens and no `sequence_lengths` (the Qwen3 ViT builds cuDNN's form in its own metadata), so
   that backend ends in an AssertionError. Here the layer builds cuDNN's form itself from the token boundaries, on the
   GPU, bucketed as MMEncoderAttention's own helpers bucket it (batch 8/16/32/64, longest page to a power of two:
   cuDNN caches a graph per pair). Measured alone at the encoder's shape on a quiet card (encoder_cudnn.py): FP8 with
   its quantizing 61 ms a page over 27 layers, FlashAttention 4 78, cuDNN bf16 88.
   vLLM refuses FP8 on capability 12.x ("cuDNN has no FP8 SDPA engine for SM 12x"); with cuDNN 9.24 it runs here.
   With this class registered, a server asked for FP8 (`--mm-encoder-attn-dtype fp8`) gets it on this card: the
   layer's own FP8 set-up is let through that one check. Accuracy is for the CER to say.

Under torch.compile (compile_mm_encoder) the scales must be static (`--mm-encoder-fp8-scale-path`): dynamic scaling
moves a Python counter each call.
"""

def register() -> None:
    from vllm.model_executor import custom_op

    if "MMEncoderAttention" in custom_op.op_registry_oot:  # plug-ins load in every process, and may load twice
        return
    import torch
    from vllm.logger import init_logger
    from vllm.model_executor.layers.attention import mm_encoder_attention as layer
    from vllm.platforms import current_platform
    from vllm.utils.math_utils import round_up
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.vllm_flash_attn import flash_attn_interface

    logger = init_logger("vllm.encoder_attention_oot")
    INT32 = 2**31

    def sm120() -> bool:
        capability = current_platform.get_device_capability()
        return capability is not None and capability.major == 12

    @custom_op.CustomOp.register_oot(name="MMEncoderAttention")
    class EncoderAttention(layer.MMEncoderAttention):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.cudnn = self.attn_backend == AttentionBackendEnum.FLASHINFER
            if self.cudnn:  # for a packed call too large for cuDNN's int32 offsets
                self._fa_version = get_flash_attn_version(head_size=self.head_size)
            if self._fa_version == 2 and sm120() and flash_attn_interface.FA4_AVAILABLE:
                self._fa_version = 4
                if not self.cudnn:
                    logger.warning_once("encoder attention runs FlashAttention 4 (SM120 forward, registered class)")
            if self.cudnn:
                logger.warning_once("encoder attention runs cuDNN (%s)", "FP8" if self.fp8_enabled else "bf16")

        def _init_fp8_state(self) -> None:
            if not sm120():
                return super()._init_fp8_state()
            supported = layer.is_flashinfer_cudnn_fp8_prefill_attn_supported
            layer.is_flashinfer_cudnn_fp8_prefill_attn_supported = lambda: True  # for this call only
            try:
                return super()._init_fp8_state()
            finally:
                layer.is_flashinfer_cudnn_fp8_prefill_attn_supported = supported

        def forward_cuda(self, query, key, value, cu_seqlens=None, max_seqlen=None, sequence_lengths=None):
            if self.cudnn and sequence_lengths is None and cu_seqlens is not None:
                return self._forward_cudnn_from_token_bounds(query, key, value, cu_seqlens, max_seqlen)
            return super().forward_cuda(query, key, value, cu_seqlens, max_seqlen, sequence_lengths)

        def _forward_cudnn_from_token_bounds(self, query, key, value, cu_seqlens, max_seqlen):
            """query/key/value: (1, tokens, heads * head size), views into the layer's fused qkv output;
            cu_seqlens: int32 page boundaries in tokens on the GPU; max_seqlen: the longest page, a CPU scalar."""
            tokens = query.shape[-2]
            q, k, v = (x.view(tokens, -1, self.head_size) for x in (query, key, value))
            heads = q.shape[1]
            if self.fp8_enabled:  # quantized copies are contiguous, head size padded
                stride_qko = stride_v = heads * round_up(self.head_size, self._fp8_pad_to)
            else:  # the wrapper makes q and k contiguous; v stays a view with the qkv buffer's token stride
                stride_qko, stride_v = heads * self.head_size, v.stride(0)
            if tokens * max(stride_qko, stride_v) >= INT32:
                return self._forward_fa(query, key, value, cu_seqlens, max_seqlen)
            pages = cu_seqlens.shape[0] - 1
            padded = next((b for b in layer.FLASHINFER_BATCH_BUCKETS if b >= pages),
                          round_up(pages, layer.FLASHINFER_BATCH_BUCKETS[0]))
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            bounds = cu_seqlens
            if padded != pages:  # as add_padding_to_seqlens: empty pages at the end
                lengths = torch.cat([lengths, lengths.new_zeros(padded - pages)])
                bounds = torch.cat([bounds, bounds[-1:].expand(padded - pages)])
            offsets = torch.cat([bounds * stride_qko, bounds * stride_v])
            # bucket_flashinfer_max_seqlen without leaving tensors: the next power of two from 1024
            longest = torch.clamp(max_seqlen, min=layer.FLASHINFER_MAX_SEQLEN_BUCKETS[0]).to(torch.float32)
            longest = (2 ** torch.ceil(torch.log2(longest))).to(torch.int32)
            out = self._forward_flashinfer(q, k, v, offsets, longest, lengths)
            return out.reshape(*query.shape[:-1], heads * self.head_size)
