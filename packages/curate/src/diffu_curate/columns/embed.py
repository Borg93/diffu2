"""DINOv3 and TIPSv2 whole-scan vectors for every pool scan with labelled lines (CURATION E40).

Made as embed_pages.py made them for the 45,000 first described scans, so a head fitted on those reads these: the
scan fitted to 448 px on its longer side (both sides a multiple of 112), and of each model the class token and the
mean patch token, each normalised, 2,048 numbers a model. The scans are taken in an order shuffled once, so those
embedded at any moment are a random sample of the pools; scans of one shape go through the models together. With them
the scan's mean saturation (0 to 1: a greyscale microfilm scan is near 0, a colour scan above about 0.05), read off
the same fitted image. Parquet part files (image, dinov3, tipsv2, saturation) in OUT, 20,000 scans a part; a scan in a
part is not embedded again.

    CUDA_VISIBLE_DEVICES=1 uv run diffu-curate columns embed OUT SHARD SHARDS [LIMIT]

IMAGES=<file of scan paths, one a line> (or --images) embeds those instead of the pools; DEVICE=cpu (or --device cpu)
runs without a GPU (a check).
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from diffu_curate.writing import quiet_threads

Image.MAX_IMAGE_PIXELS = None
LONG, BATCH, PART = 448, 32, 20000
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
TIPS = "google/tipsv2-l14"
ROWS = pa.schema(
    [
        ("image", pa.utf8()),
        ("dinov3", pa.list_(pa.float16(), 2048)),
        ("tipsv2", pa.list_(pa.float16(), 2048)),
        ("saturation", pa.float32()),
    ]
)


class Scans(Dataset):
    """The scans at ``images``, each fitted to :data:`LONG` px, as uint8 tensors with their mean saturation."""

    def __init__(self, images: list[str]) -> None:
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor | None, float]:
        try:
            with Image.open(self.images[index]) as scan:
                scan.draft("RGB", (2400, 2400))
                scan = scan.convert("RGB")
            scale = LONG / max(scan.size)
            size = (max(28, round(scan.width * scale / 112) * 112), max(28, round(scan.height * scale / 112) * 112))
            fitted = scan.resize(size, Image.Resampling.BICUBIC)
            saturation = float(np.asarray(fitted.convert("HSV"))[..., 1].mean()) / 255
            return index, torch.from_numpy(np.asarray(fitted)).permute(2, 0, 1), saturation
        except (OSError, ValueError):  # an unreadable or truncated scan; anything else is a bug and stops the run
            return index, None, 0.0


def vectors(dino, tips, x: torch.Tensor, device: str) -> tuple[np.ndarray, np.ndarray]:
    """The two models' vectors of a batch of scans of one shape (uint8, B x 3 x H x W)."""
    x = x.to(device).float() / 255
    patches = (x.shape[2] // 16) * (x.shape[3] // 16)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    seen = dino(pixel_values=((x - mean) / std).to(dino.dtype)).last_hidden_state.float()
    d = torch.cat([F.normalize(seen[:, 0], dim=1), F.normalize(seen[:, -patches:].mean(1), dim=1)], dim=1)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        token, _, patch = tips(x)
    t = torch.cat([F.normalize(token[:, 0].float(), dim=1), F.normalize(patch.float().mean(1), dim=1)], dim=1)
    return d.cpu().numpy().astype(np.float16), t.cpu().numpy().astype(np.float16)


def write(
    out: Path, shard: int, images: list[str], d: list[np.ndarray], t: list[np.ndarray], saturation: list[float]
) -> None:
    """Write a part of ``out``: the scans ``images``, their vectors and saturation."""

    def column(rows: list[np.ndarray]) -> pa.FixedSizeListArray:
        return pa.FixedSizeListArray.from_arrays(pa.array(np.concatenate(rows).ravel(), pa.float16()), 2048)

    table = pa.table(
        {"image": images, "dinov3": column(d), "tipsv2": column(t), "saturation": pa.array(saturation, pa.float32())},
        schema=ROWS,
    )
    part = out / f"part-{shard}-{time.time_ns()}.parquet"
    unfinished = part.with_suffix(".unfinished")
    pq.write_table(table, unfinished)
    unfinished.replace(part)  # a run stopped while writing leaves no part a later run would trip on


def embed_scans(
    out: Path,
    shard: int,
    shards: int,
    limit: int | None = None,
    images_file: Path | None = None,
    device: str = "cuda",
    workers: int = 20,
    scans: Path = Path("runs/htr/curate/scans.lance"),
) -> None:
    """Embed this shard's part of the pool scans with labelled lines in ``scans`` (or of the scans named one a line in
    ``images_file``) not yet in a part of ``out``, at most ``limit``, read by ``workers`` loaders."""
    from transformers import AutoModel

    if device == "cuda":  # on a GPU the main process only stacks batches, yet torch's idle threads took 8 cores
        quiet_threads()  # from the loaders (measured 18 Nov: 47 scans a second with them, 70 without)
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))  # torch is loaded: the variable alone comes too late
    half = device == "cuda"
    out.mkdir(parents=True, exist_ok=True)
    if images_file is not None:
        images = [line.strip() for line in images_file.open(encoding="utf-8") if line.strip()]
    else:
        images = (
            lance.dataset(str(scans))
            .to_table(columns=["image"], filter="pool != 'gt' AND lines > 0")
            .column("image")
            .to_pylist()
        )
        random.Random(0).shuffle(images)
    done = {
        image
        for part in out.glob("part-*.parquet")
        for image in pq.read_table(part, columns=["image"]).column("image").to_pylist()
    }
    todo = [image for image in images[shard::shards] if image not in done][:limit]
    print(len(images), "scans;", len(done), "embedded before;", len(todo), "to embed in this shard", flush=True)
    dino = AutoModel.from_pretrained(DINO, dtype=torch.bfloat16 if half else torch.float32).to(device).eval()
    tips = AutoModel.from_pretrained(TIPS, trust_remote_code=True).vision_encoder.to(device).eval()
    loader = DataLoader(
        Scans(todo), batch_size=1, num_workers=workers, collate_fn=lambda batch: batch[0], prefetch_factor=8
    )
    waiting: dict[tuple[int, int], list[tuple[int, torch.Tensor, float]]] = {}
    names: list[str] = []
    d_rows: list[np.ndarray] = []
    t_rows: list[np.ndarray] = []
    s_rows: list[float] = []
    lost = 0
    start = time.time()

    def run(batch: list[tuple[int, torch.Tensor, float]]) -> None:
        d, t = vectors(dino, tips, torch.stack([x for _, x, _ in batch]), device)
        names.extend(todo[i] for i, _, _ in batch)
        d_rows.append(d)
        t_rows.append(t)
        s_rows.extend(s for _, _, s in batch)

    with torch.inference_mode():
        for n, (i, x, saturation) in enumerate(loader):
            if x is None:
                lost += 1
            else:
                held = waiting.setdefault((x.shape[1], x.shape[2]), [])
                held.append((i, x, saturation))
                if len(held) == BATCH:
                    run(held)
                    held.clear()
            if len(names) >= PART:
                write(out, shard, names, d_rows, t_rows, s_rows)
                names.clear()
                d_rows.clear()
                t_rows.clear()
                s_rows.clear()
            if n % 2000 == 1999:
                print(f"{n + 1} scans, {(n + 1) / (time.time() - start):.1f} a second, {lost} unreadable", flush=True)
        for held in waiting.values():
            if held:
                run(held)
    if names:
        write(out, shard, names, d_rows, t_rows, s_rows)
    print(f"done {len(todo) - lost} of {len(todo)} in {time.time() - start:.0f} s, {lost} unreadable", flush=True)
