"""Clusters of the described scans, by Toponymy's clusterers (CURATION E87): the clustering half of Toponymy, no names.

Toponymy forms clusters from vectors alone, so the scans' image vectors go in; its names need the captions and an LLM
and come in a second step. Here each kind of vector is clustered both ways Toponymy offers:

- ``toponymy``: its own layered HDBSCAN (fast_hdbscan inside) on a low-dimensional UMAP map of the vectors;
- ``evoc``: EVoC on the vectors themselves.

Vectors: ``qwen8b`` (Qwen3-VL-Embedding 8B on the scan's image: image and text share its space) and ``both``
(DINOv3 and TIPSv2 side by side, each normalised: image alone). Every layer's labels go to OUT/labels.parquet, a line
a layer to OUT/layers.jsonl: clusters, the share left unclustered, the largest cluster's share, and the agreement (AMI)
of the clustered scans with the VL model's kind of scan (E21's measure; six kinds, one of them most of the scans, so a
low figure), with its layout and with the pool.

Run with the environment in /mnt/scratch/gabriel/envs/toponymy (LIMIT scans for a trial; all without):
    NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system /mnt/scratch/gabriel/envs/toponymy/venv/bin/python \
        runs/htr/curate/prototypes/toponymy_clusters.py OUT [LIMIT]
"""

import json
import sys
import time
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import umap
from sklearn.metrics import adjusted_mutual_info_score
from toponymy.clustering import EVoCClusterer, ToponymyClusterer

HOME = Path("runs/htr/curate")
MAP_DIMS = (2, 5)
MIN_SIZES = (10, 50)
NOISE = (0.3, 0.5)


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def load(limit: int | None) -> tuple[list[str], dict[str, list[str]], dict[str, np.ndarray]]:
    """The described scans that hold every vector: their images, what is known of each, and the vectors by name."""
    held = lance.dataset(str(HOME / "scan_embeddings.lance")).to_table().sort_by("image")
    images = held["image"].to_pylist()
    if limit:
        keep = sorted(np.random.default_rng(0).choice(len(images), limit, replace=False).tolist())
        held = held.take(keep)
        images = held["image"].to_pylist()
    rows = lance.dataset(str(HOME / "scans.lance")).to_table(
        columns=["image", "vl_kind", "vl_layout", "pool", "dinov3", "tipsv2"],
        filter="vl_caption IS NOT NULL AND dinov3 IS NOT NULL AND tipsv2 IS NOT NULL",
    )
    rows = rows.filter(pc.is_in(rows["image"], value_set=pa.array(images))).sort_by("image")
    index = {image: k for k, image in enumerate(images)}
    order = [index[image] for image in rows["image"].to_pylist()]
    wide = lambda column, table: np.stack(table[column].combine_chunks().flatten().to_numpy().reshape(len(table), -1))  # noqa: E731
    qwen = wide("qwen8b", held).astype(np.float32)[order]
    both = np.concatenate([_unit(wide(name, rows).astype(np.float32)) for name in ("dinov3", "tipsv2")], axis=1)
    known = {name: [str(value) for value in rows[name].to_pylist()] for name in ("vl_kind", "vl_layout", "pool")}
    return rows["image"].to_pylist(), known, {"qwen8b": _unit(qwen), "both": _unit(both)}


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    images, known, spaces = load(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(f"{len(images):,} scans; " + ", ".join(f"{name}: {len(set(v))}" for name, v in known.items()), flush=True)
    labels: dict[str, list[int]] = {}
    with (out / "layers.jsonl").open("w", encoding="utf-8") as lines:

        def keep(name: str, layers: list, seconds: float) -> None:
            for depth, layer in enumerate(layers):
                found = np.asarray(layer.cluster_labels)
                inside = found >= 0
                sizes = np.bincount(found[inside]) if inside.any() else np.zeros(1)
                row = {
                    "run": name,
                    "layer": depth,
                    "clusters": int((sizes > 0).sum()),
                    "unclustered": round(1 - float(inside.mean()), 4),
                    "largest": round(float(sizes.max() / len(found)), 4),
                    **{
                        f"ami_{name.removeprefix('vl_')}": round(
                            float(adjusted_mutual_info_score(np.asarray(values)[inside], found[inside])), 4
                        )
                        if inside.sum() > 1
                        else None
                        for name, values in known.items()
                    },
                    "seconds": round(seconds),
                }
                lines.write(json.dumps(row) + "\n")
                lines.flush()
                labels[f"{name}:{depth}"] = found.tolist()
                print(row, flush=True)

        for space, vectors in spaces.items():
            for dims in MAP_DIMS:
                start = time.time()
                placed = umap.UMAP(n_components=dims, metric="cosine", n_neighbors=15, min_dist=0.0, random_state=0)
                low = placed.fit_transform(vectors)
                took = time.time() - start
                if dims == 2:
                    labels[f"{space}:map_x"], labels[f"{space}:map_y"] = low[:, 0].tolist(), low[:, 1].tolist()
                for size in MIN_SIZES:
                    start = time.time()
                    fitted = ToponymyClusterer(min_clusters=6, base_min_cluster_size=size).fit(low, vectors)
                    keep(f"{space} toponymy umap{dims} min{size}", fitted.cluster_layers_, took + time.time() - start)
            for noise in NOISE:
                start = time.time()
                fitted = EVoCClusterer(min_clusters=6, noise_level=noise).fit(None, vectors)
                keep(f"{space} evoc noise{noise}", fitted.cluster_layers_, time.time() - start)
    pq.write_table(pa.table({"image": images, **known, **labels}), out / "labels.parquet")
    print("written", out / "labels.parquet", flush=True)


if __name__ == "__main__":
    main()
