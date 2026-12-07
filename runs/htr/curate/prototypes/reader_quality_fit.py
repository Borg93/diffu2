"""A quality model for the reader's own reading, fitted on the held-out pages (CURATION E89).

The table is reader_quality_table.py's: a row a page the reader never trained on, its real error (``cer``, ``bad``
over 0.10) and features read from its answer and the page image alone. Two ways of holding out, both by whole volumes:

- five folds of whole volumes over all pages (GroupKFold);
- fitted on the dev pages (974 pages of 5 volumes), asked about the test pages (197 pages of 79 volumes): the harder
  question, new archives.

Models: LightGBM and KumoTabular (in context, 8 estimators), as quality_predictor_reader.py calls them, on the answer
features, the image features, and both. Printed: AUC and average precision for ``bad``, Spearman for ``cer``, and the
share of the bad pages among the worst-scored 10, 20 and 30 %. OUT holds every page's out-of-fold predictions.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 nice -n 10 /mnt/scratch/gabriel/envs/sdm/bin/python \
        runs/htr/curate/prototypes/reader_quality_fit.py TABLE.parquet OUT.parquet [lgb,kumo]
"""

import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sdm  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ANSWER = [
    "tokens", "chars", "words", "lines", "blocks", "classes", "text_blocks_share", "unparsed_chars", "line_chars_median",
    "line_chars_spread", "short_lines_share", "line_height_median", "line_height_spread", "box_area", "box_area_largest",
    "box_left", "box_right", "box_top", "box_bottom", "digit_share", "upper_share", "other_share", "word_chars_mean",
    "long_words_share", "distinct_words_share", "repeated_runs_share", "compression",
]  # fmt: skip
IMAGE = ["width", "height", "aspect", "brightness", "contrast", "saturation", "dark_share", "edge_strength"]
WRITING = ["written", "boxed", "written_in_boxes", "boxes_filled", "written_outside"]  # reader_quality_writing.py
CERTAINTY = [
    "logp_mean",
    "logp_min",
    "logp_q05",
    "logp_q25",
    "unsure_share",
    "doubtful_share",
    "margin_mean",
    "margin_q10",
    "entropy_mean",
    "entropy_q90",
    "line_logp_min",
    "line_logp_q10",
    "unsure_lines_share",
    "run_logp_min",
    "layout_logp_mean",
    "overruled_share",
]  # fmt: skip  (reader_quality_confidence.py: the reader's own token probabilities)
SECOND = ["second_distance", "second_chars_ratio", "second_chars"]  # the second reader's agreement
THREADS = int(os.environ.get("OMP_NUM_THREADS", 16))


def boosted(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], target: str) -> np.ndarray:
    params = dict(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, verbose=-1, n_jobs=THREADS,
    )  # fmt: skip
    if target == "bad":
        return lgb.LGBMClassifier(**params).fit(train[columns], train[target]).predict_proba(test[columns])[:, 1]
    return lgb.LGBMRegressor(**params).fit(train[columns], train[target]).predict(test[columns])


def kumo(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], target: str) -> np.ndarray:
    kind = "categorical" if target == "bad" else "numerical"
    frame = pd.concat([train, test])[[*columns, target]].reset_index(drop=True)
    table = sdm.TableTensor.from_pandas(
        df=frame, stypes=sdm.infer_stypes(frame, overrides={target: kind}), device="cpu"
    )
    model = sdm.models.KumoTabular(device="cpu")
    model.fit(x=table[: len(train)].drop_columns(target), y=table[: len(train), target], num_estimators=8)
    out = model.predict(table[len(train) :].drop_columns(target))
    values = out[:, "1"].numerical if kind == "categorical" else out.numerical.mean(dim=-1, keepdim=True)
    model.clear()
    return values.float().cpu().numpy().reshape(len(test), -1)[:, 0]


def report(name: str, pages: pd.DataFrame, bad: np.ndarray, cer: np.ndarray, seconds: float) -> dict[str, object]:
    order = np.argsort(-bad)
    found = np.cumsum(pages.bad.to_numpy()[order]) / max(1, pages.bad.sum())
    row = {
        "what": name,
        "pages": len(pages),
        "bad": int(pages.bad.sum()),
        "auc": roc_auc_score(pages.bad, bad),
        "ap": average_precision_score(pages.bad, bad),
        "spearman": spearmanr(pages.cer, cer).statistic,
        "top10": found[len(pages) // 10],
        "top20": found[len(pages) // 5],
        "top30": found[3 * len(pages) // 10],
        "seconds": seconds,
    }
    print(
        f"{name:58} AUC {row['auc']:.3f}, AP {row['ap']:.3f} | CER Spearman {row['spearman']:.3f} | worst 10/20/30 % "
        f"hold {row['top10']:.0%}/{row['top20']:.0%}/{row['top30']:.0%} of the bad | {seconds:.0f} s",
        flush=True,
    )
    return row


def main() -> None:
    table, out = Path(sys.argv[1]), Path(sys.argv[2])
    wanted = (sys.argv[3] if len(sys.argv) > 3 else "lgb,kumo").split(",")
    if out.exists():
        raise FileExistsError(f"{out} exists: give a new file")
    pages = pd.read_parquet(table)
    pages["tokens"] = pd.to_numeric(pages.tokens, errors="coerce").astype("float64")
    print(f"{len(pages)} pages, {pages.volume.nunique()} volumes, bad {pages.bad.mean():.1%}", flush=True)
    folds = list(GroupKFold(5).split(pages, groups=pages.volume))
    dev, test = np.flatnonzero(pages.part == "dev"), np.flatnonzero(pages.part == "test")
    models = {"lgb": ("LightGBM", boosted), "kumo": ("KumoTabular", kumo)}
    rows = []
    for key in wanted:
        label, fit = models[key]
        sets = [("answer", ANSWER), ("image", IMAGE), ("answer + image", ANSWER + IMAGE)]
        if set(WRITING) <= set(pages.columns):
            sets = [("answer", ANSWER), ("writing", WRITING), ("answer + writing", ANSWER + WRITING)]
        if set(CERTAINTY) <= set(pages.columns):
            held = ANSWER + [c for c in WRITING if c in pages.columns]
            sets = [
                ("answer + writing", held),
                ("certainty", CERTAINTY),
                ("answer + writing + certainty", held + CERTAINTY),
            ]
            if set(SECOND) <= set(pages.columns):
                sets += [("second reader", SECOND), ("all", held + CERTAINTY + SECOND)]
        for columns_name, columns in sets:
            start = time.time()
            bad, cer = np.zeros(len(pages)), np.zeros(len(pages))
            for train, held in folds:
                bad[held] = fit(pages.iloc[train], pages.iloc[held], columns, "bad")
                cer[held] = fit(pages.iloc[train], pages.iloc[held], columns, "cer")
            name = f"{label}, {columns_name}"
            rows.append(report(f"{name}; five folds of volumes", pages, bad, cer, time.time() - start))
            pages[f"p_{name}"], pages[f"c_{name}"] = bad, cer
            start = time.time()
            asked = pages.iloc[test]
            bad_new = fit(pages.iloc[dev], asked, columns, "bad")
            cer_new = fit(pages.iloc[dev], asked, columns, "cer")
            rows.append(report(f"{name}; fitted on dev, asked on test", asked, bad_new, cer_new, time.time() - start))
    out.parent.mkdir(parents=True, exist_ok=True)
    pages.to_parquet(out)
    pd.DataFrame(rows).to_csv(out.with_suffix(".tsv"), sep="\t", index=False)
    alone = sorted(
        (
            (max(a := roc_auc_score(pages.bad, pages[c].fillna(pages[c].median())), 1 - a), c)
            for c in ANSWER + IMAGE + CERTAINTY + SECOND
            if c in pages.columns
        ),
        reverse=True,
    )[:10]
    print("one feature alone (AUC):", ", ".join(f"{c} {a:.3f}" for a, c in alone))


if __name__ == "__main__":
    main()
