"""Export the reader (a fine-tune of nvidia/Nemotron-3.5-Parse) to three float32 ONNX graphs.

Run (CPU only, about 3 minutes, writes about 2.8 GB):

    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 nice -n 10 \
      /mnt/scratch/gabriel/envs/onnx_parse/bin/python runs/htr/onnx/export_onnx.py \
      --model /mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader \
      --out /mnt/scratch/gabriel/htr/onnx_1207/fp32

Graphs (names follow the transformers.js layout of the community exports):

  vision_encoder.onnx        pixel_values [rows, cols, 768] float32 (the processor's packed patches,
                             reshaped to the patch grid), content_sizes [1, 2] int64
                             -> image_features [1, rows*cols/4 + 1, 1024]
                             Patch embedding, content-normalized position interpolation, 10 class
                             tokens, 27 ViT blocks and the neck are all inside the graph.
  embed_tokens.onnx          input_ids [batch, seq] int64 -> inputs_embeds [batch, seq, 1024]
                             (scaled by sqrt(1024), as the model does)
  decoder_model_merged.onnx  inputs_embeds [batch, seq, 1024], attention_mask [batch, past + seq] int64,
                             past_key_values.{0..9}.{key,value} [batch, 8, past, 64]
                             -> logits [batch, 1, 72512] (last position only),
                                present.{0..9}.{key,value} [batch, 8, past + seq, 64]
                             The causal mask is built inside the graph from the shapes.

The wrappers below restate the forward pass of hf_nemotron_parse_modeling.py with tensors instead of
Python integers so that page size stays dynamic; parity.py checks them against the unmodified model.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import onnx
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

PATCH = 16
SOURCE_GRID = 128
CLASS_TOKENS = 10
KV_HEADS = 8
HEAD_DIM = 64
LAYERS = 10


class VisionEncoder(nn.Module):
    """RadioWithNeck.forward for one page, with the page size taken from tensor shapes."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        radio = encoder.model_encoder.radio_model
        self.vit = radio.model
        self.summary_idxs = [int(i) for i in radio.summary_idxs.tolist()]

    def positions(self, rows: int, cols: int, content_sizes: torch.Tensor) -> torch.Tensor:
        """hf_prefix_geometry._normalized_2d_position_pages, content-normalized branch.

        The single-patch branch (adaptive_avg_pool2d when the content is at most 16 px on a side)
        is not exported; run_onnx.py refuses such pages.
        """
        pos_embed = self.vit.patch_generator.pos_embed
        grid = pos_embed.reshape(1, SOURCE_GRID, SOURCE_GRID, -1).permute(0, 3, 1, 2)
        content_height = content_sizes[0, 0]
        content_width = content_sizes[0, 1]
        content_rows = int(((content_height + PATCH - 1) // PATCH).item())
        content_cols = int(((content_width + PATCH - 1) // PATCH).item())
        torch._check(content_rows >= 2)
        torch._check(content_cols >= 2)
        torch._check(content_rows <= SOURCE_GRID)
        torch._check(content_cols <= SOURCE_GRID)
        page = F.interpolate(
            grid.float(), size=(content_rows, content_cols), mode="bilinear", align_corners=False, antialias=True
        )
        content_h = content_height.to(torch.float32)
        content_w = content_width.to(torch.float32)
        row_starts = torch.arange(rows, dtype=torch.float32) * PATCH
        col_starts = torch.arange(cols, dtype=torch.float32) * PATCH
        row_extents = (content_h - row_starts).clamp(min=0.0, max=float(PATCH))
        col_extents = (content_w - col_starts).clamp(min=0.0, max=float(PATCH))
        normalized_y = torch.minimum(row_starts + 0.5 * row_extents, content_h) / content_h
        normalized_x = torch.minimum(col_starts + 0.5 * col_extents, content_w) / content_w
        grid_y = normalized_y[:, None].expand(rows, cols)
        grid_x = normalized_x[None, :].expand(rows, cols)
        sampling = torch.stack((2.0 * grid_x - 1.0, 2.0 * grid_y - 1.0), dim=-1)
        page = F.grid_sample(page, sampling.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=False)
        return page.flatten(2).permute(0, 2, 1)

    def forward(self, pixel_values: torch.Tensor, content_sizes: torch.Tensor) -> torch.Tensor:
        rows, cols = pixel_values.shape[0], pixel_values.shape[1]
        generator = self.vit.patch_generator
        patches = generator.embedder(pixel_values.reshape(1, rows * cols, 768))
        patches = patches + self.positions(rows, cols, content_sizes)
        hidden = torch.cat((generator.cls_token.token.unsqueeze(0), patches), dim=1)
        for block in self.vit.blocks:
            hidden = block(hidden)
        neck = self.encoder
        summary = hidden[:, self.summary_idxs].flatten(1)
        features = hidden[:, CLASS_TOKENS:]
        features = neck.layer_norm1(neck.conv1(features.transpose(1, 2)).transpose(1, 2))
        features = features.transpose(1, 2).reshape(1, 1024, rows, cols)
        features = neck.layer_norm2(neck.conv2(features).flatten(2).transpose(1, 2))
        summary = neck.layer_norm3(neck.sum_proj(summary)).unsqueeze(1)
        return torch.cat((features, summary), dim=1)


class EmbedTokens(nn.Module):
    """_ScaledEmbedding.forward."""

    def __init__(self, embedding: nn.Module) -> None:
        super().__init__()
        self.embedding = embedding

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


class Decoder(nn.Module):
    """NemotronParseDecoder.forward + lm_head, with the KV cache as explicit tensors."""

    def __init__(self, decoder: nn.Module, lm_head: nn.Module) -> None:
        super().__init__()
        self.decoder = decoder
        self.lm_head = lm_head

    def attend(
        self,
        attn: nn.Module,
        hidden: torch.Tensor,
        past_key: torch.Tensor,
        past_value: torch.Tensor,
        allowed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """_GQAAttention.forward; DynamicCache.update is the concatenation along the time axis."""
        batch, length, _ = hidden.shape
        q = attn.q_proj(hidden).view(batch, length, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).view(batch, length, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden).view(batch, length, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        k = torch.cat((past_key, k), dim=-2)
        v = torch.cat((past_value, v), dim=-2)
        repeat = attn.num_heads // attn.num_kv_heads
        output = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(repeat, dim=1),
            v.repeat_interleave(repeat, dim=1),
            attn_mask=allowed,
            dropout_p=0.0,
        )
        return attn.out_proj(output.transpose(1, 2).reshape(batch, length, -1)), k, v

    def forward(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, *past: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        length = inputs_embeds.shape[1]
        total = attention_mask.shape[1]
        causal = torch.arange(total)[None, :] <= (torch.arange(length)[:, None] + (total - length))
        allowed = causal[None, None] & attention_mask.bool()[:, None, None, :]
        hidden = self.decoder.layernorm_embedding(inputs_embeds)
        present: list[torch.Tensor] = []
        for index, layer in enumerate(self.decoder.layers):
            attended, key, value = self.attend(
                layer.self_attn, layer.self_attn_layer_norm(hidden), past[2 * index], past[2 * index + 1], allowed
            )
            hidden = hidden + attended
            hidden = hidden + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(hidden))))
            present += [key, value]
        hidden = self.decoder.layer_norm(hidden)
        return (self.lm_head(hidden[:, -1:]), *present)


def save_with_one_data_file(program: torch.onnx.ONNXProgram, path: Path) -> None:
    """Write graph + one weights file named <graph>.onnx_data next to it."""
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        first = Path(scratch) / path.name
        program.save(str(first), external_data=True)
        proto = onnx.load(str(first), load_external_data=True)
        onnx.save_model(
            proto,
            str(path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=path.name + "_data",
            size_threshold=1024,
        )
    (path.parent / (path.name + "_data")).chmod(0o644)


def export_vision(model: nn.Module, out: Path, opset: int) -> None:
    rows, cols = 8, 12
    example = (torch.randn(rows, cols, 768), torch.tensor([[rows * PATCH - 5, cols * PATCH - 20]]))
    grid_rows = torch.export.Dim("rows", min=2, max=SOURCE_GRID)
    quarter_cols = torch.export.Dim("quarter_cols", min=1, max=SOURCE_GRID // 4)
    program = torch.onnx.export(
        VisionEncoder(model.encoder).eval(),
        example,
        dynamo=True,
        opset_version=opset,
        input_names=["pixel_values", "content_sizes"],
        output_names=["image_features"],
        dynamic_shapes=({0: grid_rows, 1: 4 * quarter_cols}, None),
    )
    save_with_one_data_file(program, out / "vision_encoder.onnx")


def export_embed(model: nn.Module, out: Path, opset: int) -> None:
    program = torch.onnx.export(
        EmbedTokens(model.decoder.embed_tokens).eval(),
        (torch.tensor([[2, 0, 50004], [5, 6, 7]]),),
        dynamo=True,
        opset_version=opset,
        input_names=["input_ids"],
        output_names=["inputs_embeds"],
        dynamic_shapes=({0: torch.export.Dim("batch"), 1: torch.export.Dim("seq")},),
    )
    save_with_one_data_file(program, out / "embed_tokens.onnx")


def export_decoder(model: nn.Module, out: Path, opset: int) -> None:
    batch, seq, past_len = 2, 3, 5
    past = tuple(torch.randn(batch, KV_HEADS, past_len, HEAD_DIM) for _ in range(2 * LAYERS))
    example = (torch.randn(batch, seq, 1024), torch.ones(batch, past_len + seq, dtype=torch.int64), *past)
    b, s, p = torch.export.Dim("batch"), torch.export.Dim("seq"), torch.export.Dim("past")
    names = [f"past_key_values.{i}.{kind}" for i in range(LAYERS) for kind in ("key", "value")]
    outputs = ["logits"] + [f"present.{i}.{kind}" for i in range(LAYERS) for kind in ("key", "value")]
    program = torch.onnx.export(
        Decoder(model.decoder, model.lm_head).eval(),
        example,
        dynamo=True,
        opset_version=opset,
        input_names=["inputs_embeds", "attention_mask", *names],
        output_names=outputs,
        dynamic_shapes=(
            {0: b, 1: s},
            {0: b, 1: torch.export.Dim.AUTO},
            tuple({0: b, 2: p} for _ in range(2 * LAYERS)),
        ),
    )
    save_with_one_data_file(program, out / "decoder_model_merged.onnx")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--opset", type=int, default=21)
    parser.add_argument("--only", choices=["vision", "embed", "decoder"], action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(str(args.model), trust_remote_code=True, dtype=torch.float32).eval()
    assert math.isclose(model.decoder.embed_tokens.embed_scale, math.sqrt(1024))
    steps = {"vision": export_vision, "embed": export_embed, "decoder": export_decoder}
    with torch.no_grad():
        for name in args.only or list(steps):
            steps[name](model, args.out, args.opset)
            print(f"exported {name}", flush=True)
    info = {
        "source": str(args.model),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "exporter": "torch.onnx.export(dynamo=True)",
        "opset": args.opset,
        "dtype": "float32",
    }
    (args.out / "export_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
