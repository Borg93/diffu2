"""What E87 left open after the clusters and their names: the unclustered scans, and EVoC's finer layers.

1. **The unclustered third.** Toponymy's clusterer leaves 27 to 39 % of the scans in no cluster at the layer looked
   at. Rule tried: a scan joins the cluster most of its K nearest clustered scans are in (cosine, on the vectors the
   clusters were made from). Measured on scans that have a cluster, by hiding it: once with a fifth of the *volumes*
   held out (a scan of a volume never seen: what a scan without a caption from the 3 million meets), once with a fifth
   of the scans held out at random (other scans of its own volume stay: what an unclustered scan here meets). Also
   printed: how near the unclustered scans lie to their neighbours against how near the held-out clustered ones lie,
   to see whether they are outliers or only thin regions.
2. **EVoC by itself.** Toponymy's ``EVoCClusterer`` asks EVoC for about ``min_clusters`` clusters and so returns one
   layer of 6; EVoC run directly returns every layer it finds.

Reads OUT/names_<space>.parquet (toponymy_names.py); writes OUT/rest.jsonl (a line a measure),
OUT/assigned_<space>.parquet (image, cluster before, cluster after, the vote's share) and OUT/evoc_labels.parquet.

    NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system /mnt/scratch/gabriel/envs/toponymy/venv/bin/python \
        runs/htr/curate/prototypes/toponymy_rest.py OUT [LAYER]
"""

import json
import sys
import time
from pathlib import Path

import evoc
import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.metrics import adjusted_mutual_info_score
from toponymy_clusters import HOME, load

NEIGHBOURS = 15
HELD_OUT = 0.2
EVOC_MIN_SIZES = (10, 50)
CHUNK = 2048


def nearest(base: np.ndarray, queries: np.ndarray, k: int = NEIGHBOURS) -> tuple[np.ndarray, np.ndarray]:
    """For each query its k most similar base rows (unit vectors: the dot product is the cosine) and the similarities."""
    rows, sims = [], []
    for start in range(0, len(queries), CHUNK):
        scores = queries[start : start + CHUNK] @ base.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        rows.append(top)
        sims.append(np.take_along_axis(scores, top, axis=1))
    return np.concatenate(rows), np.concatenate(sims)


def vote(neighbour_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The label most of a row's neighbours carry, and the share of the neighbours that carry it."""
    winners, shares = [], []
    for row in neighbour_labels:
        values, counts = np.unique(row, return_counts=True)
        winners.append(values[counts.argmax()])
        shares.append(counts.max() / len(row))
    return np.asarray(winners), np.asarray(shares)


def hidden_agreement(vectors: np.ndarray, found: np.ndarray, hidden: np.ndarray) -> dict[str, float]:
    """Hide the cluster of the ``hidden`` clustered scans, vote it back from the other clustered scans."""
    base = np.flatnonzero((found >= 0) & ~hidden)
    asked = np.flatnonzero((found >= 0) & hidden)
    rows, sims = nearest(vectors[base], vectors[asked])
    voted, share = vote(found[base][rows])
    right = voted == found[asked]
    sure = share >= 0.8
    return {
        "asked": len(asked),
        "agree": round(float(right.mean()), 4),
        "sure_share": round(float(sure.mean()), 4),
        "agree_when_sure": round(float(right[sure].mean()), 4),
        "nearest_similarity_median": round(float(np.median(sims.max(axis=1))), 4),
    }


def volumes_of(images: list[str]) -> np.ndarray:
    rows = lance.dataset(str(HOME / "scans.lance")).to_table(columns=["image", "volume"])
    rows = rows.filter(pc.is_in(rows["image"], value_set=pa.array(images)))
    by_image = dict(zip(rows["image"].to_pylist(), rows["volume"].to_pylist(), strict=True))
    return np.asarray([str(by_image[image]) for image in images])


def main() -> None:
    out = Path(sys.argv[1])
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    images, known, spaces = load(None)
    volumes = volumes_of(images)
    rng = np.random.default_rng(0)
    names = np.unique(volumes)
    held_volumes = np.isin(volumes, rng.choice(names, int(len(names) * HELD_OUT), replace=False))
    held_scans = rng.random(len(images)) < HELD_OUT
    print(f"{len(images):,} scans in {len(names):,} volumes", flush=True)
    evoc_labels: dict[str, list[int]] = {}
    with (out / "rest.jsonl").open("w", encoding="utf-8") as lines:

        def keep(row: dict[str, object]) -> None:
            lines.write(json.dumps(row) + "\n")
            lines.flush()
            print(row, flush=True)

        for space, vectors in spaces.items():
            named = pq.read_table(out / f"names_{space}.parquet", columns=["image", f"cluster_{layer}"])
            if named["image"].to_pylist() != images:
                raise ValueError(f"names_{space}.parquet lists other scans than the tables do now")
            found = np.asarray(named[f"cluster_{layer}"].to_pylist())
            low = np.stack(
                [
                    pq.read_table(out / "labels.parquet", columns=[f"{space}:map_{axis}"]).column(0).to_numpy()
                    for axis in "xy"
                ],
                axis=1,
            ).astype(np.float32)
            head = {"space": space, "layer": layer, "clusters": int(found.max()) + 1}
            keep(
                {
                    **head,
                    "measure": "held-out volumes",
                    "on": "vectors",
                    **hidden_agreement(vectors, found, held_volumes),
                }
            )
            keep({**head, "measure": "held-out scans", "on": "vectors", **hidden_agreement(vectors, found, held_scans)})
            inside = np.flatnonzero(found >= 0)
            outside = np.flatnonzero(found < 0)
            rows, sims = nearest(vectors[inside], vectors[outside])
            voted, share = vote(found[inside][rows])
            centres = np.stack([low[found == cluster].mean(axis=0) for cluster in range(int(found.max()) + 1)])
            keep(
                {
                    **head,
                    "measure": "the unclustered scans",
                    "on": "vectors",
                    "asked": len(outside),
                    "sure_share": round(float((share >= 0.8).mean()), 4),
                    "split_share": round(float((share < 0.5).mean()), 4),
                    "nearest_similarity_median": round(float(np.median(sims.max(axis=1))), 4),
                    "map_distance_to_voted_median": round(
                        float(np.median(np.linalg.norm(low[outside] - centres[voted], axis=1))), 3
                    ),
                }
            )
            after, vote_share = found.copy(), np.ones(len(found), dtype=np.float32)
            after[outside], vote_share[outside] = voted, share
            pq.write_table(
                pa.table({"image": images, "cluster": found, "cluster_filled": after, "vote_share": vote_share}),
                out / f"assigned_{space}.parquet",
            )
            for size in EVOC_MIN_SIZES:
                start = time.time()
                fitted = evoc.EVoC(base_min_cluster_size=size, random_state=0).fit(vectors)
                for depth, labels in enumerate(fitted.cluster_layers_):
                    labels = np.asarray(labels)
                    clustered = labels >= 0
                    sizes = np.bincount(labels[clustered])
                    keep(
                        {
                            "space": space,
                            "measure": f"evoc min{size}",
                            "layer": depth,
                            "clusters": int((sizes > 0).sum()),
                            "unclustered": round(1 - float(clustered.mean()), 4),
                            "largest": round(float(sizes.max() / len(labels)), 4),
                            "ami_toponymy": round(
                                float(
                                    adjusted_mutual_info_score(
                                        found[clustered & (found >= 0)], labels[clustered & (found >= 0)]
                                    )
                                ),
                                4,
                            ),
                            "ami_pool": round(
                                float(
                                    adjusted_mutual_info_score(np.asarray(known["pool"])[clustered], labels[clustered])
                                ),
                                4,
                            ),
                            "seconds": round(time.time() - start),
                        }
                    )
                    evoc_labels[f"{space} evoc min{size}:{depth}"] = labels.tolist()
    pq.write_table(pa.table({"image": images, **evoc_labels}), out / "evoc_labels.parquet")
    print("written", out / "evoc_labels.parquet", flush=True)


if __name__ == "__main__":
    main()
