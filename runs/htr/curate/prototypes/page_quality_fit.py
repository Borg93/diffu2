"""A quality score for a page of an opening, against the scan's score copied to both its pages (CURATION E91).

The table is ``page_calibration.py``'s with the scan's out-of-fold score beside each page (the pools' ``quality_bad``
is a scan's). Features, all of which the built pool pages hold too: the scan's score and its disagreement, the page's
own disagreement with the reader, the label's and the reading's characters, the label's lines, the side; and, where
the table holds them, the page's writing columns (how much of its writing the label's boxes hold). Five folds of
whole volumes; LightGBM and KumoTabular (in context, 8 estimators), as ``reader_quality_fit.py`` calls them. Printed:
AUC and average precision for the page's ``bad``, and the share of bad pages among those kept when as many pages are
kept as the scan's score under 0.2 keeps.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 nice -n 10 /mnt/scratch/gabriel/envs/sdm/bin/python \
        runs/htr/curate/prototypes/page_quality_fit.py PAGES_SCORED.parquet OUT.parquet [lgb,kumo]
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reader_quality_fit import boosted, kumo  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

SCAN = ["scan_score", "scan_disagreement"]
PAGE = ["disagreement", "label_chars", "read_chars", "chars_ratio", "old_lines", "right_side"]
WRITING = ["page_covered", "page_written", "page_labelled", "page_filled"]  # the writing layer against the label's boxes
KEPT_AS = 0.2  # the scan score's cut the comparison keeps as many pages as


def report(name: str, pages: pd.DataFrame, score: np.ndarray, keep: int) -> dict[str, object]:
    kept = pages.bad.to_numpy()[np.argsort(score)[:keep]]
    row = {
        "what": name,
        "auc": roc_auc_score(pages.bad, score),
        "ap": average_precision_score(pages.bad, score),
        "bad_among_kept": kept.mean(),
    }
    print(f"{name:44} AUC {row['auc']:.3f}, AP {row['ap']:.3f} | bad among the {keep} kept {row['bad_among_kept']:.2%}")
    return row


def main() -> None:
    table, out = Path(sys.argv[1]), Path(sys.argv[2])
    wanted = (sys.argv[3] if len(sys.argv) > 3 else "lgb,kumo").split(",")
    if out.exists():
        raise FileExistsError(f"{out} exists: give a new file")
    pages = pd.read_parquet(table)
    pages = pages[pages.disagreement.notna()].reset_index(drop=True)
    pages["chars_ratio"] = pages.read_chars / pages.label_chars.clip(lower=1)
    pages["right_side"] = (pages.side == "right").astype(float)
    pages["scan_disagreement"] = pages.scan_disagreement.astype("float64")
    keep = int((pages.scan_score < KEPT_AS).sum())
    print(
        f"{len(pages)} pages of {pages.volume.nunique()} volumes, bad {pages.bad.mean():.1%}; kept {keep}", flush=True
    )
    rows = [
        report("the scan's score, copied", pages, pages.scan_score.to_numpy(), keep),
        report("the page's disagreement alone", pages, pages.disagreement.to_numpy(), keep),
    ]
    folds = list(GroupKFold(5).split(pages, groups=pages.volume))
    models = {"lgb": ("LightGBM", boosted), "kumo": ("KumoTabular", kumo)}
    for key in wanted:
        label, fit = models[key]
        sets = [("page alone", PAGE), ("scan + page", SCAN + PAGE)]
        if set(WRITING) <= set(pages.columns):  # the table with the page's writing columns joined
            sets += [("page + writing", PAGE + WRITING), ("scan + page + writing", SCAN + PAGE + WRITING)]
        for columns_name, columns in sets:
            score = np.zeros(len(pages))
            for train, held in folds:
                score[held] = fit(pages.iloc[train], pages.iloc[held], columns, "bad")
            name = f"{label}, {columns_name}"
            rows.append(report(name, pages, score, keep))
            pages[f"p_{name}"] = score
    pages.to_parquet(out)
    pd.DataFrame(rows).to_csv(out.with_suffix(".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
