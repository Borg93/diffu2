"""Every pool scan scored again by E68's KumoTabular, now with the reader's columns (CURATION F6).

    CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system nice -n 10 \\
        /mnt/scratch/gabriel/envs/sdm/bin/python runs/htr/curate/prototypes/quality_score_v2.py \\
        /mnt/scratch/gabriel/htr/quality/scores_v2 [LIMIT]

As quality_score.py (which stays as it was), with two changes: the context (the 3,651 calibration scans) carries the
reader's columns from calibration_reader_columns.py, and every pool scan's ``read_disagreement``, ``pages_read`` and
``read_looped`` are read from scans.lance beside the 30 numbers and 6 categories. A scan never read has nulls there:
they go to Kumo as NaN (``read_looped`` as 1.0 / 0.0 / NaN, ``pages_read`` NaN where null), which KumoTabular takes as
missing ("Missing Values: Handled natively", a learned missingness projection), as the 209 unread calibration scans
in its context are. Read-only on scans.lance; parquet parts in OUT_DIR (a scan a part holds is skipped, so it resumes;
run it again after the pool read has filled more scans only into a NEW folder, or the scans scored without their
reading keep that score). ``ONLY_READ=1`` scores the scans that have a reading and leaves the others for a later run
into the SAME folder (while a pool is still being read: the scans not read yet then get their score with their
reading, the ones never read without).

Beside another job on the card: ``GPU_FRACTION`` is the share of the card's memory this process may take (over it,
it ends with out-of-memory itself instead of taking the other job's) and ``BATCH`` the scans scored at once (50,000).
Each progress line says the most GPU memory the process has held.

``WEIGHTS=DIR`` (CURATION E80): a target whose fine-tuned weights DIR holds (``kumo_bad.pt``, ``kumo_cer_matched.pt``,
written by quality_finetune.py --final) is scored with them; the other with the pretrained model. The model here
holds both tasks' networks (``models.classification.*``, ``models.regression.*``); a file holds one task's.
"""
import os, sys, time, warnings

warnings.filterwarnings("ignore"); os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0"); os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
from pathlib import Path

import lance, numpy as np, pandas as pd, sdm, torch

NUM = ["width", "height", "page_confidence", "regions", "lines", "empty_lines", "chars", "words", "digit_share", "line_height_median", "line_height_spread", "line_width_median", "chars_per_100px_median", "odd_density_lines", "polygon_cover", "repeated_lines", "longest_word_run", "compression", "gutter_score", "cut_p", "table_p", "kind_p", "layout_p", "saturation", "language_p", "written", "labelled", "covered", "filled", "colour"]
CAT = ["pool", "cut_class", "kind", "layout", "language", "pool_cluster"]
READER = ["read_disagreement", "pages_read", "read_looped"]
Q = Path("/mnt/scratch/gabriel/htr/quality"); BATCH = int(os.environ.get("BATCH", 50_000))
WHICH = "pool != 'gt' AND lines > 0" + (" AND read_disagreement IS NOT NULL" if os.environ.get("ONLY_READ") == "1" else "")


def tidy(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy(); frame["colour"] = frame.colour.astype("float")
    for c in READER: frame[c] = pd.to_numeric(frame[c].astype("object"), errors="coerce").astype("float64")  # bool/int/null -> float/NaN
    for c in CAT: frame[c] = frame[c].astype("string").fillna("none").astype(str)
    return frame


def load_finetuned(model: "sdm.models.KumoTabular", folder: Path) -> list[str]:
    """Each task's fine-tuned weights that ``folder`` holds, loaded into ``model``; the targets they are for."""
    loaded = []
    for target, task in (("bad", "classification"), ("cer_matched", "regression")):
        path = folder / f"kumo_{target}.pt"
        if not path.exists(): continue
        state = torch.load(path, map_location="cpu")  # a one-task model's keys carry the task too
        assert all(key.startswith(f"models.{task}.") for key in state), [k for k in state if not k.startswith(f"models.{task}.")][:3]
        result = model.load_state_dict(state, strict=False)
        assert not result.unexpected_keys, result.unexpected_keys[:3]
        assert all(not key.startswith(f"models.{task}.") for key in result.missing_keys), [k for k in result.missing_keys if k.startswith(f"models.{task}.")][:3]
        loaded.append(target)
    return loaded


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if os.environ.get("GPU_FRACTION"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRACTION"]))
    context = pd.read_parquet(Q / "calibration.parquet").merge(pd.read_parquet(Q / "calibration_reader/columns.parquet")[["scan"] + READER], on="scan", how="left")
    context = tidy(context); n = len(context); assert n == 3651, n
    print("context:", n, "scans,", int(context.read_disagreement.notna().sum()), "with read_disagreement", flush=True)
    done = {i for part in out.glob("part-*.parquet") for i in pd.read_parquet(part, columns=["image"]).image}
    scans = lance.dataset("runs/htr/curate/scans.lance"); model = sdm.models.KumoTabular(device="cuda"); start = time.time(); scored = 0
    if os.environ.get("WEIGHTS"): print("fine-tuned weights of", os.environ["WEIGHTS"], "loaded for:", load_finetuned(model, Path(os.environ["WEIGHTS"])) or "no target (none there)", flush=True)
    for batch in scans.to_batches(columns=["image"] + NUM + CAT + READER, filter=WHICH, batch_size=BATCH):
        rows = tidy(batch.to_pandas()); rows = rows[~rows.image.isin(done)]
        if not len(rows): continue
        result = {"image": rows.image.to_numpy(), "had_reading": rows.read_disagreement.notna().to_numpy()}
        for target, kind, name in (("bad", "categorical", "quality_bad"), ("cer_matched", "numerical", "quality_cer")):
            df = pd.concat([context[NUM + CAT + READER + [target]], rows[NUM + CAT + READER].assign(**{target: context[target].iloc[0]})], ignore_index=True)
            t = sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(df, overrides={target: kind, **{c: "categorical" for c in CAT}, **{c: "numerical" for c in READER}}), device="cuda")
            with torch.amp.autocast("cuda", torch.float16):
                model.fit(x=t[:n].drop_columns(target), y=t[:n, target], num_estimators=8); got = model.predict(t[n:].drop_columns(target))
            result[name] = (got[:, "1"].numerical if kind == "categorical" else got.numerical.mean(dim=-1, keepdim=True)).float().cpu().numpy().reshape(len(rows), -1)[:, 0]
            model.clear()
        pd.DataFrame(result).to_parquet(out / f"part-{time.time_ns()}.parquet"); scored += len(rows)
        print(f"{scored} scans, {scored / (time.time() - start):.0f} a second, at most {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB of the card held", flush=True)
        if limit and scored >= limit: break
