"""vLLM general plug-in of the HTR reader's serving (CURATION E99; docs/SERVING.md). For vLLM main of 11 Dec 2026.

  ENC_FA4=4  registers one subclass of vLLM's MMEncoderAttention (encoder_attention_oot.py): FlashAttention 4 for the
             encoder on an SM120 card, cuDNN's attention fed from the encoder's page bounds
             (--mm-encoder-attn-backend FLASHINFER), and FP8 encoder attention allowed to start on this card
             (--mm-encoder-attn-dtype fp8)

Without the variable nothing is touched. (Until 12 Dec this plug-in also carried patches for the vLLM build of
29 Oct: a torch.compile fix for the RADIO encoder, FlashAttention 4 by replacing a function, newer kernel code from a
folder. vLLM main needs none of them; they are in the git history, E99.)
"""

import os


def register() -> None:
    if os.environ.get("ENC_FA4") == "4":
        from encoder_attention_oot import register as encoder_attention_oot

        encoder_attention_oot()
