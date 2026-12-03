"""E68's quality predictor again, with the reader's columns (CURATION F6): does our reader's disagreement with the old label add to the scan features?

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 nice -n 10 /mnt/scratch/gabriel/envs/sdm/bin/python \\
        runs/htr/curate/prototypes/quality_predictor_reader.py --device cpu --models lgb,kumo OUT.parquet
    CUDA_VISIBLE_DEVICES=2 /mnt/scratch/gabriel/envs/sdm/bin/python \\
        runs/htr/curate/prototypes/quality_predictor_reader.py --device cuda --models kumo OUT.parquet

A copy of quality_predictor.py (which stays as it was): the same table (/mnt/scratch/gabriel/htr/quality/calibration.parquet,
3,651 scans of 83 volumes), the same "bad", the same five folds of whole volumes (GroupKFold by volume), the same
KumoTabular and LightGBM calls. New: the reader's per-scan columns (calibration_reader_columns.py: ``pages_read``,
``read_disagreement``, ``read_looped``) joined by scan, and every model run without them (E68's numbers to reproduce)
and with them. ``--time-fold`` runs Kumo on one fold of one target and prints the seconds (to judge the device).
Printed per model: AUC (worst fold), average precision for "bad", Spearman for the matched lines' CER, and the share
of bad scans the worst-scored 10 / 20 / 30 % hold. OUT holds every scan's out-of-fold predictions.
"""
import argparse, glob, json, os, time, warnings

warnings.filterwarnings("ignore")
import lightgbm as lgb, numpy as np, pandas as pd, sdm, torch
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

Q = Path("/mnt/scratch/gabriel/htr/quality")
NUM = ["width", "height", "page_confidence", "regions", "lines", "empty_lines", "chars", "words", "digit_share", "line_height_median", "line_height_spread", "line_width_median", "chars_per_100px_median", "odd_density_lines", "polygon_cover", "repeated_lines", "longest_word_run", "compression", "gutter_score", "cut_p", "table_p", "kind_p", "layout_p", "saturation", "language_p", "written", "labelled", "covered", "filled", "colour"]
CAT = ["pool", "cut_class", "kind", "layout", "language", "pool_cluster"]
JEV = ["jev_mean", "jev_low", "jev_worst"]
READER = ["read_disagreement", "pages_read", "read_looped"]

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--device", default="cpu")
ap.add_argument("--models", default="lgb,kumo")
ap.add_argument("--reader", type=Path, default=Q / "calibration_reader/columns.parquet")
ap.add_argument("--time-fold", action="store_true")
args = ap.parse_args()
assert not args.out.exists(), f"{args.out} exists: give a new file"
DEV = args.device

m = pd.read_parquet(Q / "calibration.parquet"); m["colour"] = m.colour.astype("float")
jev = pd.DataFrame([json.loads(line) for part in glob.glob(str(Q / "jev/part-*.jsonl")) for line in open(part).read().split("\n") if line])
jev["scan"] = jev.image.map(lambda i: Path(i).stem)
m = m.merge(jev.rename(columns={"mean": "jev_mean", "low": "jev_low", "worst": "jev_worst"})[["scan"] + JEV], on="scan", how="left")
reader = pd.read_parquet(args.reader)[["scan"] + READER]
m = m.merge(reader, on="scan", how="left")
for c in READER: m[c] = pd.to_numeric(m[c].astype("object"), errors="coerce").astype("float64")  # null (not read) is NaN
print(f"scans {len(m)}; with Jev {int(m.jev_mean.notna().sum())}; with read_disagreement {int(m.read_disagreement.notna().sum())}; pages_read > 0 {int((m.pages_read > 0).sum())}", flush=True)
for c in CAT: m[c] = m[c].astype("string").fillna("none").astype("category")
folds = list(GroupKFold(5).split(m, groups=m.volume))


def kumo(train, test, columns, target, kind):
    df = pd.concat([train, test])[columns + [target]].reset_index(drop=True)
    for c in CAT:
        if c in df: df[c] = df[c].astype(str)
    t = sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(df, overrides={target: kind, **{c: "categorical" for c in CAT if c in df}}), device=DEV)
    model = sdm.models.KumoTabular(device=DEV); n = len(train)
    with torch.amp.autocast("cuda", torch.float16, enabled=DEV.startswith("cuda")):
        model.fit(x=t[:n].drop_columns(target), y=t[:n, target], num_estimators=8); out = model.predict(t[n:].drop_columns(target))
    values = (out[:, "1"].numerical if kind == "categorical" else out.numerical.mean(dim=-1, keepdim=True)).float().cpu().numpy().reshape(len(test), -1)[:, 0]
    model.clear()
    return values


def boosted(train, test, columns, target, kind):
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=int(os.environ.get("OMP_NUM_THREADS", 16)))
    model = (lgb.LGBMClassifier if kind == "categorical" else lgb.LGBMRegressor)(**params).fit(train[columns], train[target])
    return model.predict_proba(test[columns])[:, 1] if kind == "categorical" else model.predict(test[columns])


if args.time_fold:
    tr, te = folds[0]; start = time.time(); kumo(m.iloc[tr], m.iloc[te], NUM + CAT, "bad", "categorical"); a = time.time() - start
    start = time.time(); kumo(m.iloc[tr], m.iloc[te], NUM + CAT, "cer_matched", "numerical"); b = time.time() - start
    print(f"Kumo on {DEV}, one fold ({len(tr)} context, {len(te)} query rows, {len(NUM + CAT)} columns): bad {a:.0f} s, CER {b:.0f} s", flush=True)
    raise SystemExit

PLAN = {"lgb": [("LightGBM, features", boosted, NUM + CAT), ("LightGBM, features + reader", boosted, NUM + CAT + READER),
                ("LightGBM, reader only", boosted, READER), ("LightGBM, features + Jev + reader", boosted, NUM + CAT + JEV + READER)],
        "kumo_base": [("KumoTabular, features", kumo, NUM + CAT)], "kumo_reader": [("KumoTabular, features + reader", kumo, NUM + CAT + READER)],
        "kumo_jev": [("KumoTabular, features + Jev", kumo, NUM + CAT + JEV)], "kumo_jev_reader": [("KumoTabular, features + Jev + reader", kumo, NUM + CAT + JEV + READER)]}
PLAN["kumo"] = PLAN["kumo_base"] + PLAN["kumo_reader"] + PLAN["kumo_jev"] + PLAN["kumo_jev_reader"]  # about 31 min each on 16 CPU threads (3 Dec)
rows = []
for key in args.models.split(","):
    for name, fn, columns in PLAN[key]:
        start = time.time(); bad, cer = np.zeros(len(m)), np.zeros(len(m))
        for tr, te in folds:
            bad[te] = fn(m.iloc[tr], m.iloc[te], columns, "bad", "categorical"); cer[te] = fn(m.iloc[tr], m.iloc[te], columns, "cer_matched", "numerical")
        per = [roc_auc_score(m.bad.iloc[te], bad[te]) for _, te in folds]
        order = np.argsort(-bad); found = np.cumsum(m.bad.to_numpy()[order]) / m.bad.sum()
        rows.append(dict(model=name, auc=roc_auc_score(m.bad, bad), worst_fold=min(per), ap=average_precision_score(m.bad, bad), spearman=spearmanr(m.cer_matched, cer).statistic,
                         top10=found[len(m) // 10], top20=found[len(m) // 5], top30=found[3 * len(m) // 10], seconds=time.time() - start))
        m[f"p_{name}"] = bad; m[f"c_{name}"] = cer; r = rows[-1]
        print(f"{name:38} bad: AUC {r['auc']:.3f} (worst fold {r['worst_fold']:.3f}), AP {r['ap']:.3f} | CER Spearman {r['spearman']:.3f} | worst 10/20/30 % hold {r['top10']:.0%}/{r['top20']:.0%}/{r['top30']:.0%} of bad | {r['seconds']:.0f} s", flush=True)
args.out.parent.mkdir(parents=True, exist_ok=True)
m[["scan", "pool", "volume", "bad", "cer_matched"] + READER + [c for c in m if c.startswith(("p_", "c_"))]].to_parquet(args.out)
pd.DataFrame(rows).to_csv(args.out.with_suffix(".tsv"), sep="\t", index=False)
single = sorted(((max(a := roc_auc_score(m.bad, m[c].fillna(m[c].median())), 1 - a), c) for c in NUM + JEV + READER if m[c].notna().any()), reverse=True)[:8]
print("one feature alone (AUC, NaN as the median):", ", ".join(f"{c} {a:.3f}" for a, c in single), f"| bad: {m.bad.mean():.1%} of {len(m)}")
