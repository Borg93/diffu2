"""E68's quality predictor fine-tuned: does KumoTabular, its weights updated on our calibration scans, beat the same
model used in context alone? (CURATION E80; asked 3 Dec.)

    CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 /mnt/scratch/gabriel/envs/sdm/bin/python \\
        runs/htr/curate/prototypes/quality_finetune.py OUT_DIR [--target bad] [--steps 60] [--lr 1e-5]
    CUDA_VISIBLE_DEVICES= ... quality_finetune.py OUT_DIR --device cpu --size small --steps 2 --rows 600   # a smoke test

The recipe is NVIDIA's (structured-data-models, docs/source/finetuning.md and examples/tabular/finetune.py, read at
9eb0395 of 2 Dec 2026; the installed 0.3.0 holds every part it uses): the model in ``train()`` mode gives gradients;
each step draws the training rows into a context and a disjoint query (a fifth), runs ``num_train_estimators``
estimators with the output pipeline replaced by ``Identity`` (logits, or the 999 quantiles), and takes cross-entropy
(``bad``) or the pinball loss (``cer_matched``); AdamW, learning rate 1e-5, bfloat16 autocast.

One change to it, after the first try (3 Dec): a step's query is whole volumes that have no row in its context
(``--episodes volume``). With rows of any volume (the guide's way, ``--episodes row``) the training loss fell from
0.147 to 0.082 in 80 steps while the held-back volumes' loss rose from 0.142 to 0.385: a volume's pages are alike,
and the model learned to lean on the query row's own volume being in the context, which a pool scan's never is.

The comparison is quality_predictor_reader.py's: the same table (3,651 calibration scans of 83 volumes, the 30 numbers,
6 categories and the reader's 3 columns), the same five folds of whole volumes. In each fold the four training folds
are split once more by volume: four fifths to train on, one fifth to pick the step by (its loss, with the training
rows as context; step 0, the pretrained model, is a candidate, as the guide asks). The held-out fold is then predicted
twice with the whole four folds as context and 8 estimators: by the pretrained model and by the picked weights. The
pretrained model is loaded anew for every fold. Printed: AUC, average precision and the worst fold for both, and the
gain with volumes drawn again 2,000 times; OUT_DIR holds every scan's two predictions, each fold's log and, when all
five folds were compared, TARGET_summary.json (the numbers above, which kumo_finetune_gpu.sh decides by).

``--final`` fine-tunes once on all the scans (a fifth of the volumes held out to pick the step) and saves the weights
(OUT_DIR/kumo_TARGET.pt) for quality_score_v2.py: only worth running if the folds say fine-tuning wins.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sdm
import sdm.processing as sp
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
Q = Path("/mnt/scratch/gabriel/htr/quality")
source = Path("runs/htr/curate/prototypes/quality_predictor_reader.py").read_text(encoding="utf-8")
found = re.search(r"^NUM = (.*)$", source, re.M)
assert found is not None, "quality_predictor_reader.py no longer holds its NUM list"
NUM: list[str] = eval(found.group(1))  # noqa: S307 (our own file's list)
CAT = ["pool", "cut_class", "kind", "layout", "language", "pool_cluster"]
READER = ["read_disagreement", "pages_read", "read_looped"]
COLUMNS = NUM + CAT + READER

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--target", choices=("bad", "cer_matched"), default="bad")
ap.add_argument("--device", default="cuda")
ap.add_argument("--size", choices=("small", "medium", "large"), default="large")
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--every", type=int, default=5, help="steps between two looks at the held-back volumes")
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--query-fraction", type=float, default=0.2)
ap.add_argument("--episodes", choices=("volume", "row"), default="volume", help="a step's query: whole volumes, or rows of any volume")
ap.add_argument("--train-estimators", type=int, default=4)
ap.add_argument("--estimators", type=int, default=8)
ap.add_argument("--rows", type=int, default=None, help="at most so many scans (a smoke test)")
ap.add_argument("--folds", type=int, default=5, help="run only the first so many of the five folds")
ap.add_argument("--budget", type=float, default=None, help="seconds: no further fold is begun that would end after them")
ap.add_argument("--final", action="store_true")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
DEV = torch.device(args.device)
KIND = "categorical" if args.target == "bad" else "numerical"
TASK = "classification" if args.target == "bad" else "regression"
torch.manual_seed(args.seed)


def say(text: str) -> None:
    line = f"[{time.strftime('%F %T')}] {text}"
    print(line, flush=True)
    with (args.out / f"{args.target}.log").open("a", encoding="utf-8") as log:
        log.write(line + "\n")


m = pd.read_parquet(Q / "calibration.parquet")
m["colour"] = m.colour.astype("float")
m = m.merge(pd.read_parquet(Q / "calibration_reader/columns.parquet")[["scan"] + READER], on="scan", how="left")
for c in READER:
    m[c] = pd.to_numeric(m[c].astype("object"), errors="coerce").astype("float64")
for c in CAT:
    m[c] = m[c].astype("string").fillna("none").astype(str)
if args.rows:
    m = m.sample(args.rows, random_state=args.seed).reset_index(drop=True)
m["bad"] = m.bad.astype(int)
frame = m[COLUMNS + [args.target]].reset_index(drop=True)
stypes = sdm.infer_stypes(frame, overrides={args.target: KIND, **dict.fromkeys(CAT, "categorical"), **dict.fromkeys(READER, "numerical")})
table = sdm.TableTensor.from_pandas(df=frame, stypes=stypes, device=DEV)
truth = m[args.target].to_numpy()
volumes = m.volume.to_numpy()
say(f"{len(m)} scans of {len(set(volumes))} volumes; target {args.target} ({TASK}); KumoTabular {args.size} on {DEV}; {args.steps} steps at {args.lr:g}, {args.train_estimators} estimators a step, a look every {args.every}; a step's query drawn by {args.episodes}")


def rows(index: np.ndarray) -> sdm.TableTensor:
    return table[torch.as_tensor(index, device=DEV)]


def fresh() -> tuple[sdm.models.KumoTabular, sdm.Recipe]:
    model = sdm.models.KumoTabular(task=TASK, size=args.size, device=DEV)
    recipe = model.default_recipe()
    recipe.target = sp.StypeDispatch(  # the default target pipeline without the sign flip (the guide's)
        categorical=[sp.AlignCategories(), sp.ShuffleCategories(method="shift")],
        numerical=sp.Standardize(),
    )
    recipe.output = sp.Identity()  # logits (or quantiles) of each estimator, no averaging
    return model, recipe


@torch.inference_mode()
def predict(model: sdm.models.KumoTabular, context: np.ndarray, query: np.ndarray) -> np.ndarray:
    """The model's score of each query row with ``context`` as its labelled rows: P(bad), or the quantiles' mean."""
    model.eval()
    c, q = rows(context), rows(query)
    with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        out = model(
            x_context=c.drop_columns(args.target),
            y_context=c[args.target],
            x_query=q.drop_columns(args.target),
            num_estimators=args.estimators,
            generator=torch.Generator(DEV).manual_seed(args.seed),
        )
    values = out[:, "1"].numerical if KIND == "categorical" else out.numerical.mean(dim=-1, keepdim=True)
    return values.float().cpu().numpy().reshape(len(query), -1)[:, 0]


def loss_of(scores: np.ndarray, index: np.ndarray) -> float:
    """What a step is picked by: the log loss of P(bad), or the mean absolute error of the CER."""
    if KIND == "categorical":
        return float(log_loss(truth[index], np.clip(scores, 1e-6, 1 - 1e-6), labels=[0, 1]))
    return float(np.abs(scores - truth[index]).mean())


def episode(train: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The training rows drawn into a context and a query of about ``query_fraction`` of them. By volume (the
    default) the query's volumes have no row in the context, as a pool scan's volume has none among the calibration
    scans; by row a query row's own volume is in the context, which the model learns to lean on."""
    if args.episodes == "row":
        order = rng.permutation(train)
        cut = int(len(order) * args.query_fraction)
        return order[cut:], order[:cut]
    of_row = volumes[train]
    chosen: list[str] = []
    held = 0
    for name in rng.permutation(np.unique(of_row)):
        if held >= args.query_fraction * len(train):
            break
        chosen.append(name)
        held += int((of_row == name).sum())
    in_query = np.isin(of_row, chosen)
    return train[~in_query], train[in_query]


def step(model: sdm.models.KumoTabular, recipe: sdm.Recipe, optimizer: torch.optim.Optimizer, train: np.ndarray, rng: np.random.Generator) -> float:
    """One update: the training rows drawn into a context and a disjoint query (:func:`episode`)."""
    model.train()
    context, query = episode(train, rng)
    if KIND == "categorical":  # a class the query holds must be in the context
        assert set(truth[query]) <= set(truth[context]), "a class of the query is not in the context"
    c, q = rows(context), rows(query)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
        out = model(
            x_context=c.drop_columns(args.target),
            y_context=c[args.target],
            x_query=q.drop_columns(args.target),
            recipe=recipe,
            num_estimators=args.train_estimators,
        )
    y_query = q[args.target]
    if KIND == "categorical":
        views = y_query.expand(out.size(0), *y_query.shape)
        logits, y = sdm.evaluation.to_class_indices(out, views, missing_score=-torch.inf)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
    else:  # the pinball loss over the model's 999 quantile levels
        diff = y_query.numerical - out.numerical.float()
        level = torch.linspace(0.001, 0.999, 999, device=DEV)
        loss = torch.maximum(level * diff, (level - 1) * diff).mean()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def finetune(train: np.ndarray, held: np.ndarray, name: str) -> tuple[sdm.models.KumoTabular, dict, int]:
    """A fresh pretrained model, updated on ``train``; the step with the lowest loss on ``held`` is kept."""
    model, recipe = fresh()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    best = loss_of(predict(model, train, held), held)
    best_state, best_step = copy.deepcopy(model.state_dict()), 0
    say(f"{name}: step 0 (pretrained): held-back loss {best:.4f}")
    start, losses = time.time(), []
    for number in range(1, args.steps + 1):
        losses.append(step(model, recipe, optimizer, train, rng))
        if number % args.every == 0 or number == args.steps:
            scores = predict(model, train, held)
            now = loss_of(scores, held)
            extra = f", AP {average_precision_score(truth[held], scores):.3f}" if KIND == "categorical" else f", Spearman {spearmanr(truth[held], scores).statistic:.3f}"
            peak = f", {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB held at most" if DEV.type == "cuda" else ""
            say(f"{name}: step {number}: training loss {np.mean(losses[-args.every :]):.4f}, held-back loss {now:.4f}{extra}{' (best so far)' if now < best else ''}; {(time.time() - start) / number:.1f} s a step{peak}")
            if now < best:
                best, best_state, best_step = now, copy.deepcopy(model.state_dict()), number
    model.load_state_dict(best_state)
    return model, best_state, best_step


def inner_split(index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``index`` split by volume: four fifths to train on, one fifth to pick the step by."""
    train, held = next(GroupKFold(5).split(index, groups=volumes[index]))
    return index[train], index[held]


if args.final:
    train, held = inner_split(np.arange(len(m)))
    model, state, picked = finetune(train, held, "all scans")
    torch.save(state, args.out / f"kumo_{args.target}.pt")
    (args.out / f"kumo_{args.target}.json").write_text(json.dumps({"target": args.target, "size": args.size, "step": picked, "steps": args.steps, "lr": args.lr, "scans": len(m)}), encoding="utf-8")
    say(f"all scans: step {picked} kept; weights in {args.out / f'kumo_{args.target}.pt'}")
    raise SystemExit

before, after, picked_steps = np.full(len(m), np.nan), np.full(len(m), np.nan), []
folds = list(GroupKFold(5).split(m, groups=volumes))[: args.folds]
began, longest = time.time(), 0.0
for number, (outer_train, test) in enumerate(folds):
    if args.budget is not None and number > 0 and time.time() - began + longest > args.budget:
        say(f"the budget of {args.budget:.0f} s is used: {number} of {len(folds)} folds compared")
        break
    start = time.time()
    pretrained, _ = fresh()
    before[test] = predict(pretrained, outer_train, test)
    del pretrained
    train, held = inner_split(outer_train)
    model, _, picked = finetune(train, held, f"fold {number}")
    after[test] = predict(model, outer_train, test)
    picked_steps.append(picked)
    del model
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    if KIND == "categorical":
        say(f"fold {number}: {len(test)} held-out scans, {int(truth[test].sum())} bad: AUC {roc_auc_score(truth[test], before[test]):.3f} pretrained, {roc_auc_score(truth[test], after[test]):.3f} fine-tuned (step {picked}); {time.time() - start:.0f} s")
    else:
        say(f"fold {number}: {len(test)} held-out scans: Spearman {spearmanr(truth[test], before[test]).statistic:.3f} pretrained, {spearmanr(truth[test], after[test]).statistic:.3f} fine-tuned (step {picked}); {time.time() - start:.0f} s")
    longest = max(longest, time.time() - start)

done = ~np.isnan(before)
m.loc[done, ["scan", "volume", args.target]].assign(pretrained=before[done], finetuned=after[done]).to_parquet(args.out / f"{args.target}_predictions.parquet")
y, a, b = truth[done], before[done], after[done]
rng = np.random.default_rng(0)
names = np.unique(volumes[done])
where = {v: np.flatnonzero(volumes[done] == v) for v in names}


def metric(scores: np.ndarray, index: np.ndarray, which: str) -> float:
    if which == "AUC":
        return roc_auc_score(y[index], scores[index])
    if which == "AP":
        return average_precision_score(y[index], scores[index])
    return spearmanr(y[index], scores[index]).statistic


everything = np.arange(done.sum())
summary: dict[str, object] = {"target": args.target, "lr": args.lr, "steps": args.steps, "episodes": args.episodes, "scans": int(done.sum()), "steps_kept": picked_steps}
for which in ("AUC", "AP") if KIND == "categorical" else ("Spearman",):
    gains = []
    for _ in range(2000):
        draw = np.concatenate([where[v] for v in rng.choice(names, len(names))])
        if KIND == "numerical" or 0 < y[draw].sum() < len(draw):
            gains.append(metric(b, draw, which) - metric(a, draw, which))
    summary[which] = {"pretrained": float(metric(a, everything, which)), "finetuned": float(metric(b, everything, which)), "gain": float(np.mean(gains)), "low": float(np.percentile(gains, 2.5)), "high": float(np.percentile(gains, 97.5))}
    say(f"{which}: pretrained {metric(a, everything, which):.3f}, fine-tuned {metric(b, everything, which):.3f}; gain {np.mean(gains):+.3f} (95 % {np.percentile(gains, 2.5):+.3f} to {np.percentile(gains, 97.5):+.3f}, volumes drawn again)")
if KIND == "categorical":
    for label, scores in (("pretrained", a), ("fine-tuned", b)):
        order = np.argsort(-scores)
        found = np.cumsum(y[order]) / y.sum()
        n = len(y)
        say(f"{label}: the worst-scored 10/20/30 % hold {found[n // 10]:.0%}/{found[n // 5]:.0%}/{found[3 * n // 10]:.0%} of the bad scans; log loss {log_loss(y, np.clip(scores, 1e-6, 1 - 1e-6)):.4f}")
if int(done.sum()) == len(m):  # every fold compared: what kumo_finetune_gpu.sh decides by
    (args.out / f"{args.target}_summary.json").write_text(json.dumps(summary), encoding="utf-8")
say(f"steps kept in the folds: {picked_steps} of {args.steps}; scans compared {int(done.sum())}")
os._exit(0)
