"""FlashAttention 4 for the image encoder on an SM120 card, the way vLLM's docs/design/custom_op.md describes:
a subclass of MMEncoderAttention registered out of tree, so every encoder attention layer is built as this class.
CURATION E99 (ENC_FA4=3; encoder_fa4.py, ENC_FA4=1|2, is the earlier patch of fa_utils.flash_attn_varlen_func).

vLLM's default (fa_utils.get_flash_attn_version) picks FlashAttention 4 on capability 10.x only, so on an RTX PRO
6000 Blackwell (12.0) each layer holds `_fa_version = 2`. The layer passes that attribute to the attention call
(`_forward_fa` -> vit_flash_attn_wrapper), and nothing else reads it: this class sets it to 4. The decoder and the
draft never build this class. No function of vLLM is replaced.

The split count is left to the kernel (`num_splits=0`, the interface's default), so this needs the FlashAttention 4
code of vLLM from 11 Dec 2026 (FA4_CODE, fa4_kernel_code.py, or vLLM main): the code bundled on 29 Oct faults on
packed pages and wants one split named.
"""


def register() -> None:
    from vllm.model_executor import custom_op

    if "MMEncoderAttention" in custom_op.op_registry_oot:  # plug-ins load in every process, and may load twice
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.attention import MMEncoderAttention
    from vllm.platforms import current_platform
    from vllm.vllm_flash_attn import flash_attn_interface

    logger = init_logger("vllm.encoder_fa4_oot")

    @custom_op.CustomOp.register_oot(name="MMEncoderAttention")
    class EncoderAttentionFA4(MMEncoderAttention):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            capability = current_platform.get_device_capability()
            if (
                self.is_flash_attn_backend
                and self._fa_version == 2
                and capability is not None
                and capability.major == 12
                and flash_attn_interface.FA4_AVAILABLE
            ):
                self._fa_version = 4
                logger.warning_once("encoder attention runs FlashAttention 4 (SM120 forward, registered class)")
