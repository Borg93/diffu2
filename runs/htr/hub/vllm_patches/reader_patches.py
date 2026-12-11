"""vLLM general plug-in of the HTR reader's serving patches (CURATION E99); each is switched on by an environment
variable, and with none set nothing is touched.

  COMPILE_ENC=1  torch.compile for the encoder's layers (radio_compile_fix.py; needs compile_mm_encoder in the config)
  ENC_FA4=1|2    FlashAttention 4 for the encoder on an SM120 card (encoder_fa4.py); 2: one page a call
  ENC_FA4=3      the same through a registered subclass of MMEncoderAttention (encoder_fa4_oot.py): vLLM's documented
                 way; replaces no function; under test (11 Dec)
  ENC_FA4=4      for vLLM from 11 Dec: one registered subclass (encoder_attention_oot.py) that also feeds cuDNN's
                 attention for this encoder (--mm-encoder-attn-backend FLASHINFER) and lets FP8 encoder attention
                 start on this card when the server is asked for it (--mm-encoder-attn-dtype fp8)
  FA4_CODE=dir   newer FlashAttention 4 kernel code from a folder (fa4_kernel_code.py): what makes ENC_FA4=1 safe
                 on vLLM of 29 Oct
"""

import os


def register() -> None:
    if os.environ.get("FA4_CODE"):  # first: before anything imports vLLM's FlashAttention
        from fa4_kernel_code import register as fa4_kernel_code

        fa4_kernel_code()
    if os.environ.get("COMPILE_ENC") == "1":
        from vllm.model_executor.models import radio

        if not hasattr(radio, "RadioLayer"):  # vLLM from 31 Oct 2026 carries the fix itself (its own RadioLayer)
            from radio_compile_fix import register as compile_fix

            compile_fix()
    if os.environ.get("ENC_FA4") in ("1", "2"):  # after the compile fix: it wraps the encoder's forward
        from encoder_fa4 import register as encoder_fa4

        encoder_fa4()
    if os.environ.get("ENC_FA4") == "3":
        from encoder_fa4_oot import register as encoder_fa4_oot

        encoder_fa4_oot()
    if os.environ.get("ENC_FA4") == "4":
        from encoder_attention_oot import register as encoder_attention_oot

        encoder_attention_oot()
