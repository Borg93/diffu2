"""Names for the described scans' clusters, by Toponymy (CURATION E87): the naming half.

The clusters are Toponymy's own (``toponymy_clusters.py``: the 2-D map saved there, smallest cluster 50), made from the
scans' image vectors; the names come from the scans' captions (``vl_caption``): keyphrases and central examples of each
cluster go to an LLM. Both models run on the CPU so that nothing shares GPU 2 with a training run: the LLM is
Qwen3-VL-2B-Instruct (text only here), the keyphrases' embedder EmbeddingGemma 2.

    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= /mnt/scratch/gabriel/envs/toponymy/venv/bin/python \
        runs/htr/curate/prototypes/toponymy_names.py LABELS.parquet SPACE OUT_DIR      (SPACE: both or qwen8b)

Writes OUT_DIR/names_SPACE.json (a layer: each cluster's name and size) and OUT_DIR/names_SPACE.parquet (each scan's
cluster and its name, a layer a column pair).
"""

import json
import sys
from glob import glob
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer
from toponymy import Toponymy
from toponymy.clustering import ToponymyClusterer
from toponymy.llm_wrappers import HuggingFaceNamer

sys.path.insert(0, str(Path(__file__).parent))
import toponymy_clusters  # noqa: E402

HUB = Path.home() / ".cache/huggingface/hub"


def snapshot(repo: str) -> str:
    return sorted(glob(str(HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / "*")))[-1]


def main() -> None:
    labels, space, out = pq.read_table(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    images, _, spaces = toponymy_clusters.load(None)
    assert images == labels["image"].to_pylist(), "the scans are not those of the clustering"
    held = lance.dataset("runs/htr/curate/scans.lance").to_table(
        columns=["image", "vl_caption"], filter="vl_caption IS NOT NULL"
    )
    caption = dict(zip(held["image"].to_pylist(), held["vl_caption"].to_pylist(), strict=True))
    captions = [caption[image] for image in images]
    low = np.stack([labels[f"{space}:map_x"].to_numpy(), labels[f"{space}:map_y"].to_numpy()], axis=1)
    model = Toponymy(
        llm_wrapper=HuggingFaceNamer(snapshot("Qwen/Qwen3-VL-2B-Instruct"), device="cpu"),
        text_embedding_model=SentenceTransformer(snapshot("google/embeddinggemma-2"), device="cpu", model_kwargs={"dtype": torch.float32}),
        clusterer=ToponymyClusterer(min_clusters=6, base_min_cluster_size=50),
        object_description="one-sentence descriptions of scanned archive pages",
        corpus_description="scans of Swedish archive volumes from the 17th to the 20th century",
    )
    model.fit(captions, spaces[space], low)
    columns: dict[str, list] = {"image": images}
    summary = []
    for depth, (layer, names) in enumerate(zip(model.cluster_layers_, model.topic_names_, strict=True)):
        found = np.asarray(layer.cluster_labels)
        sizes = np.bincount(found[found >= 0], minlength=len(names))
        summary.append(
            {
                "layer": depth,
                "unclustered": round(float((found < 0).mean()), 4),
                "clusters": [{"cluster": k, "name": name, "scans": int(sizes[k])} for k, name in enumerate(names)],
            }
        )
        columns[f"cluster_{depth}"] = found.tolist()
        columns[f"name_{depth}"] = [names[k] if k >= 0 else None for k in found.tolist()]
    (out / f"names_{space}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    pq.write_table(pa.table(columns), out / f"names_{space}.parquet")
    for layer in summary:
        print(
            f"layer {layer['layer']}: {len(layer['clusters'])} clusters",
            [c["name"] for c in layer["clusters"]][:12],
            flush=True,
        )


if __name__ == "__main__":
    main()
