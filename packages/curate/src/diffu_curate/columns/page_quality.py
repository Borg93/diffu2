"""A quality score for every built page of an opening, as ``page_quality_bad`` of train_pages.lance (CURATION E91).

    flock runs/htr/curate/scans.lock uv run --with lightgbm diffu-curate columns page-quality [--no-join]

The pools' ``quality_bad`` is a scan's: both pages of an opening hold the same value, and one page in ten of a bad
scan is good. E91 measured a page model on the calibration pages (per-page truth of 3,636 scans, five folds of whole
volumes): LightGBM on the scan's score and the page's own columns finds bad pages at AUC 0.920 against the scan's
score's 0.885. This step fits that model on every calibration page with a reading and scores the built pages.

Features, the same on both sides: the scan's score (``quality_bad``) and the scan's disagreement with the reader
(scans.lance ``read_disagreement``), the page's own disagreement, the label's and the reading's characters and their
ratio, the label's lines, whether the page is a right page. No calibration page is a built page (the sets leave the
ground truth's volumes out), so every score is of a page the model has not seen. The table is tagged first
(``before-page-quality-DATE``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import lance
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from diffu_curate.table import add_features

CALIBRATION = Path("/mnt/scratch/gabriel/htr/page_quality/pages_scored_1207.parquet")  # by page_calibration.py
FEATURES = [
    "scan_score", "scan_disagreement", "disagreement", "label_chars", "read_chars", "chars_ratio", "old_lines",
    "right_side",
]  # fmt: skip
# prototypes/reader_quality_fit.py's settings, which E91 measured
PARAMETERS = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "verbose": -1,
    "random_state": 0,
}
COLUMN = "page_quality_bad"


def calibration_pages(table: Path) -> pd.DataFrame:
    """The calibration pages that have a reading, with the model's features and the page's ``bad``."""
    pages = pd.read_parquet(table)
    pages = pages[pages.disagreement.notna()].reset_index(drop=True)
    pages["chars_ratio"] = pages.read_chars / pages.label_chars.clip(lower=1)
    pages["right_side"] = (pages.side == "right").astype(float)
    pages[FEATURES] = pages[FEATURES].astype("float64")
    return pages


def built_pages(pages: Path, scans: Path) -> pd.DataFrame:
    """Every built page with the model's features under the calibration's names."""
    wanted = ["page", "image", "side", "label_chars", "label_lines", "read_chars", "read_disagreement", "quality_bad"]
    built = lance.dataset(str(pages)).to_table(columns=wanted).to_pandas()
    of_scan = lance.dataset(str(scans)).to_table(columns=["image", "read_disagreement"]).to_pandas()
    built = built.merge(of_scan.rename(columns={"read_disagreement": "scan_disagreement"}), on="image", how="left")
    built = built.rename(
        columns={"quality_bad": "scan_score", "read_disagreement": "disagreement", "label_lines": "old_lines"}
    )
    built["chars_ratio"] = built.read_chars / built.label_chars.clip(lower=1)
    built["right_side"] = (built.side == "right").astype(float)
    built[FEATURES] = built[FEATURES].astype("float64")
    return built


def held_out_auc(pages: pd.DataFrame) -> float:
    """The model's AUC on the calibration pages over five folds of whole volumes (E91 measured 0.920)."""
    score = np.zeros(len(pages))
    for train, held in GroupKFold(5).split(pages, groups=pages.volume):
        model = lgb.LGBMClassifier(**PARAMETERS).fit(pages.iloc[train][FEATURES], pages.iloc[train].bad)
        score[held] = model.predict_proba(pages.iloc[held][FEATURES])[:, 1]
    return float(roc_auc_score(pages.bad, score))


def score_pages(pages: Path, scans: Path, calibration: Path = CALIBRATION, *, join: bool = True) -> pd.DataFrame:
    """Fit on the calibration pages, score every built page, and join the scores to ``pages`` unless told not to.

    Returns:
        The built pages with their features and ``page_quality_bad`` (null where a feature the model needs is not
        known: a page whose scan has no reading).
    """
    known = calibration_pages(calibration)
    print(f"{len(known):,} calibration pages, bad {known.bad.mean():.1%}; held-out AUC {held_out_auc(known):.3f}")
    model = lgb.LGBMClassifier(**PARAMETERS).fit(known[FEATURES], known.bad)
    built = built_pages(pages, scans)
    scored = built.disagreement.notna() & built.scan_score.notna()
    built[COLUMN] = np.where(scored, model.predict_proba(built[FEATURES])[:, 1], np.nan).astype("float32")
    print(f"{len(built):,} built pages, {int(scored.sum()):,} scored")
    middle = pd.DataFrame({"calibration": known[FEATURES].median(), "built": built.loc[scored, FEATURES].median()})
    print("medians of the features, calibration pages against built pages:\n" + middle.round(4).to_string())
    gain = pd.Series(model.booster_.feature_importance("gain"), FEATURES)
    print("share of the model's gain:\n" + (gain / gain.sum()).round(3).to_string())
    if join:
        table = lance.dataset(str(pages))
        tag = f"before-page-quality-{date.today():%d%b}".lower()
        if tag not in table.tags.list():
            table.tags.create(tag, table.version)
        features = pa.Table.from_pandas(built[["page", COLUMN]], preserve_index=False)
        features = features.set_column(0, "page", features["page"].cast(table.schema.field("page").type))
        matched = add_features(pages, features, key="page")
        after = lance.dataset(str(pages))
        print(f"{matched:,} pages joined as {COLUMN}; version {table.version} (tagged {tag}) -> {after.version}")
    return built
