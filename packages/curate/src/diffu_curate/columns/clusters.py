"""A cluster and its name for every embedded scan, as columns of scans.lance: `pool_cluster`, `pool_cluster_name`
(CURATION E65).

    flock runs/htr/curate/scans.lock uv run diffu-curate columns clusters [CLUSTERS]

K-means (64 by default) on the `pca` column (the first 64 components of the DINOv3 and TIPSv2 vectors, each scan
of unit length), over the pools and the ground truth together. A cluster's name says what its scans mostly are by
the columns (class, table, colour, language, pool) and the words the VL model's captions use more in it than
elsewhere. A first, plain clustering: every scan gets a cluster, none is left out as noise. The centres are kept in
heads/pool_cluster_centres.npy.
"""

from __future__ import annotations

from pathlib import Path

import lance
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from diffu_curate.table import add_features

COLUMNS = ["image", "pool", "pca", "cut_class", "is_table", "colour", "language", "vl_caption"]


def _share(part: pd.DataFrame, mask: pd.Series) -> float:
    return float(mask.mean()) if len(part) else 0.0


def _name(cluster: int, part: pd.DataFrame, words: dict[int, str]) -> str:
    """What the scans of a cluster mostly are, by the columns, and the words their captions use more than others'."""
    classes = part.cut_class.value_counts(normalize=True)
    said = [f"{classes.index[0]} {classes.iloc[0]:.0%}"]
    tables = _share(part, part.is_table.fillna(False).astype(bool))
    if tables > 0.3:
        said.append(f"tables {tables:.0%}")
    if _share(part, part.colour.fillna(False).astype(bool)) > 0.5:
        said.append("colour")
    other = part.language[part.language.notna() & (part.language != "swedish")]
    if len(other) / max(1, part.language.notna().sum()) > 0.15:
        said.append(f"{other.value_counts().index[0]} {len(other) / part.language.notna().sum():.0%}")
    pool = part.pool.value_counts(normalize=True)
    said.append(f"{pool.index[0]} {pool.iloc[0]:.0%}")
    return f"{cluster:02d}: " + "; ".join(said) + (f" | {words[cluster]}" if cluster in words else "")


def cluster_scans(home: Path, clusters: int = 64) -> None:
    """Cluster every scan of ``home/scans.lance`` with a ``pca`` into ``clusters``, name the clusters, join both."""
    held = lance.dataset(str(home / "scans.lance"))
    t = held.to_table(columns=COLUMNS, filter="pca IS NOT NULL").to_pandas()
    Z = np.stack(t.pca.to_numpy()).astype(np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    fitted = MiniBatchKMeans(n_clusters=clusters, random_state=0, batch_size=20000, n_init=3, max_iter=200).fit(Z)
    t["cluster"] = fitted.labels_.astype(np.int32)
    sizes = t.cluster.value_counts()
    print(len(t), "scans in", clusters, "clusters; sizes from", int(sizes.min()), "to", int(sizes.max()), flush=True)
    captions = t[t.vl_caption.notna()].groupby("cluster").vl_caption.apply(" ".join)
    tfidf = TfidfVectorizer(stop_words="english", token_pattern=r"[a-zA-Z]{4,}", max_df=0.6, sublinear_tf=True)
    scores = tfidf.fit(captions).transform(captions)
    vocab = np.array(tfidf.get_feature_names_out())
    words = {
        cluster: ", ".join(vocab[np.asarray(scores[row].todense()).ravel().argsort()[::-1][:4]])
        for row, cluster in enumerate(captions.index)
    }
    names = {cluster: _name(cluster, part, words) for cluster, part in t.groupby("cluster")}
    t["name"] = t.cluster.map(names)
    for cluster in t.cluster.value_counts().index[:64]:
        print(f"{int((t.cluster == cluster).sum()):8,}  {names[cluster]}")
    features = pa.table(
        {
            "image": pa.array(t.image, pa.utf8()),
            "pool_cluster": pa.array(t.cluster, pa.int32()),
            "pool_cluster_name": pa.array(t.name, pa.utf8()),
        }
    )
    print(f"{add_features(home / 'scans.lance', features):,} scans given pool_cluster and pool_cluster_name")
    np.save(home / "heads/pool_cluster_centres.npy", fitted.cluster_centers_.astype(np.float32))
