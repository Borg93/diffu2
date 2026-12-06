"""A head on the scan embeddings that says whether a scan is to be cut, fitted on the marks made by hand (CURATION E36).

Marks: :func:`diffu_curate.columns.marks.hand_marks`. Logistic head on the normalised Qwen3-VL-Embedding 8B vectors;
scored with the volumes held out, then fitted on every mark and run over every scan in scan_embeddings.lance. Its
answer and P(cut) become the columns head_cut and head_p_cut of scans.lance.

    flock runs/htr/curate/scans.lock uv run diffu-curate columns cut-head
"""

from __future__ import annotations

from pathlib import Path

import lance
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

from diffu_curate.columns.marks import hand_marks
from diffu_curate.table import add_features


def _head() -> LogisticRegression:
    return LogisticRegression(max_iter=3000, C=10, class_weight="balanced")


def fit_cut_head(home: Path) -> None:
    """Score the head with whole volumes held out, fit it on every mark and join its answers to ``home/scans.lance``."""
    held = lance.dataset(str(home / "scan_embeddings.lance")).to_table().to_pandas()
    X = normalize(np.stack(held.qwen8b.to_numpy()).astype(np.float32))
    images = held.image.to_numpy()
    mark = hand_marks(home)
    known = np.isin(images, mark.index)
    y = mark.loc[images[known]].to_numpy()
    volume = np.array([str(Path(image).parent) for image in images[known]])
    print(known.sum(), "marked scans with a vector;", pd.Series(y).value_counts().to_dict(), flush=True)
    guess = np.empty(len(y), dtype=object)
    p_cut = np.zeros(len(y))
    for fit, out in GroupKFold(5).split(X[known], y, volume):
        head = _head().fit(X[known][fit], y[fit])
        guess[out] = head.predict(X[known][out])
        p_cut[out] = head.predict_proba(X[known][out])[:, list(head.classes_).index("cut")]
    print(f"volumes held out: accuracy {np.mean(guess == y):.3f}")
    print(pd.crosstab(pd.Series(y, name="mark"), pd.Series(guess, name="head")))
    not_cut = y != "cut"
    for floor in (None, 0.8, 0.9, 0.95):
        says = guess != "cut" if floor is None else p_cut < floor
        print(
            f"{'head says not cut' if floor is None else f'P(cut) < {floor}':18} not-to-cut found "
            f"{says[not_cut].mean():.3f} | cut held back {says[~not_cut].mean():.3f}"
        )
    head = _head().fit(X[known], y)
    answer = head.predict(X)
    p = head.predict_proba(X)[:, list(head.classes_).index("cut")]
    features = pa.table({"image": images, "head_cut": answer.astype(str), "head_p_cut": p.astype(np.float32)})
    matched = add_features(home / "scans.lance", features)
    print(matched, "scans given head_cut;", pd.Series(answer).value_counts().to_dict())
