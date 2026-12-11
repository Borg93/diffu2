"""torch.compile for the RADIO image encoder in our vLLM build (CURATION E99).

vLLM issue 63414: `--compilation-config.compile_mm_encoder true` kills the engine on the first page of Nemotron Parse
('NoneType' object has no attribute 'cu_seqlens'). Its fix (pull request 63415, merged 31 Oct 2026) is 194 commits
after our build (0.33.0rc1.dev234, 29 Oct) and does not apply to it as a patch (the encoder was rewritten between), so
this is the same fix written for our build's classes, loaded as a vLLM general plug-in: nothing in the environment is
edited. With compile_mm_encoder off the layer is not compiled and runs as before.

The three faults, as the pull request names them:
1. the layer marked dimension 0 of its input dynamic, but RADIO packs every page's patches into dimension 1;
2. the varlen metadata travelled in a dataclass, so its length could not be marked dynamic: it is now two tensors;
3. the metadata was built only for two pages or more, while vLLM traces with two and serves one: a compiled layer now
   always gets it (one page: cu_seqlens [0, n], plain attention over one sequence).

Load: put this folder on PYTHONPATH (parse_serve.sh does, COMPILE_ENC=1 turns the compiling on).
"""

from itertools import accumulate

import torch
from torch import nn


def register() -> None:
    from vllm.compilation.decorators import should_torch_compile_mm_encoder, support_torch_compile
    from vllm.model_executor.models import intern_vit, radio
    from vllm.utils.torch_utils import async_tensor_h2d

    if getattr(radio, "_compile_fix_63415", False):
        return
    radio._compile_fix_63415 = True
    attention_cls = radio.RadioParallelAttention

    def attention_forward(self, x, cu_seqlens=None, max_seqlen=None):
        qkv, _ = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        if self.qk_normalization:
            q, k = self._apply_qk_norm(q, k)
        out = self.attn(q, k, v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        out, _ = self.proj(out)
        return out

    attention_cls.forward = attention_forward

    @support_torch_compile(
        # the batch is always 1 here; the packed patches in dimension 1 and the number of pages are what vary
        dynamic_arg_dims={"hidden_states": 1, "cu_seqlens": 0},
        enable_if=should_torch_compile_mm_encoder,
        is_encoder=True,
    )
    class RadioVisionEncoderLayer(nn.Module):
        """InternVisionEncoderLayer with RADIO's attention: the same modules under the same names."""

        def __init__(self, config, quant_config=None, *, num_dummy_heads: int = 0, prefix: str = "") -> None:
            super().__init__()
            self.embed_dim = config.hidden_size
            self.intermediate_size = config.intermediate_size
            self.norm_type = config.norm_type
            self.attn = attention_cls(
                config, quant_config=quant_config, num_dummy_heads=num_dummy_heads, prefix=f"{prefix}.attn"
            )
            self.mlp = intern_vit.InternMLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")
            norm = intern_vit.NORM2FN[self.norm_type]
            self.norm1 = norm(self.embed_dim, eps=config.layer_norm_eps)
            self.norm2 = norm(self.embed_dim, eps=config.layer_norm_eps)
            self.ls1 = nn.Parameter(config.initializer_factor * torch.ones(self.embed_dim))
            self.ls2 = nn.Parameter(config.initializer_factor * torch.ones(self.embed_dim))

        def forward(
            self,
            hidden_states: torch.Tensor,
            cu_seqlens: torch.Tensor | None = None,
            max_seqlen: torch.Tensor | None = None,
        ) -> torch.Tensor:
            attended = self.attn(self.norm1(hidden_states), cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
            hidden_states = hidden_states + attended * self.ls1
            return hidden_states + self.mlp(self.norm2(hidden_states)) * self.ls2

    radio.RadioVisionEncoderLayer = RadioVisionEncoderLayer  # RadioVisionEncoder looks the name up when it is built

    def encoder_forward(self, inputs_embeds, mask_meta=None):
        hidden_states = inputs_embeds
        cu_seqlens = max_seqlen = None
        unpack = None
        if mask_meta is not None:
            # metadata means a packed batch, and the compiled graph bakes dimension 0 as 1
            assert hidden_states.shape[0] == 1
            cu_seqlens, max_seqlen = mask_meta.cu_seqlens, mask_meta.max_seqlen
        elif len(self.layers) and not self.layers[0].do_not_compile:
            # a compiled layer keeps the form it was traced with: always hand it a packed batch and its metadata
            batch, length, width = hidden_states.shape
            unpack = (batch, length)
            hidden_states = hidden_states.reshape(1, batch * length, width)
            cu_seqlens = torch.arange(
                0, (batch + 1) * length, length, dtype=torch.int32, device=hidden_states.device
            )
            max_seqlen = torch.tensor(length, dtype=torch.int32)  # on the CPU, as vLLM's attention wrappers ask
        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        if unpack is not None:
            hidden_states = hidden_states.reshape(unpack[0], unpack[1], -1)
        return hidden_states

    radio.RadioVisionEncoder.forward = encoder_forward

    def metadata_from_seq_lens(self, seq_lens, device):
        assert len(seq_lens) > 0
        # torch.tensor(list, device=cuda) is a blocking copy from pageable memory on every encoder call
        cu_seqlens = async_tensor_h2d(list(accumulate(seq_lens, initial=0)), device=device, dtype=torch.int32)
        return radio.MaskMetadata(cu_seqlens=cu_seqlens, max_seqlen=torch.tensor(max(seq_lens), dtype=torch.int32))

    radio.RadioInternVisionModel._inter_image_mask_metadata_from_seq_lens = metadata_from_seq_lens
