"""Jev's engine timed on a fixed list of lines, one setting a run (CURATION E79).

    PY=packages/htr_train/envs/vllm/.venv/bin/python
    CUDA_VISIBLE_DEVICES= $PY runs/htr/curate/prototypes/jev_speed.py prepare OUT [--every 22]
    CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 $PY runs/htr/curate/prototypes/jev_speed.py run OUT TAG \
        [--renderer 8 --cache-gb 0] [--batched-tokens 65536] [--min-pixels 4096] [--memory 0.3] [--go FILE]
    $PY runs/htr/curate/prototypes/jev_speed.py compare OUT BASE TAG [TAG ...]

``prepare`` (CPU) cuts and draws the lines of every N-th calibration scan (/mnt/scratch/gabriel/htr/quality/
jev_pairs.tsv, the 3,651 scans whose truth is known) exactly as ``diffu_htr_train.jev.score`` does, and saves the
prompts, so that a timed run holds the engine alone. ``run`` starts vLLM with one setting, scores other lines to warm
up, then every line in one call: lines a second, how busy the card was meanwhile, and each line's score in
OUT/TAG.json. ``--go FILE`` waits for FILE after the warm-up, so that several runs can be timed at once on one card.
``compare`` sets the scores of each TAG against BASE's: the largest difference, the lines that change side at 0.5,
and the scans' share of low lines.

What the settings are: ``--renderer`` is vLLM's ``renderer_num_workers`` (threads that prepare the prompts; the
offline pooling path uses them, and needs the processor cache off: ``--cache-gb 0``); ``--batched-tokens`` its
``max_num_batched_tokens`` (16,384 by default on this card: about 67 lines a step); ``--min-pixels`` the image
processor's floor, 65,536 pixels as Jev was trained (a line crop is 48 pixels high and is enlarged to reach it:
about 72 tokens an image; at 4,096 it keeps its size: about 26) -- a change of what the model sees, so its scores
are compared before it is used.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import time
from pathlib import Path
from typing import Annotated

import typer

# The publishing folder: the checkpoint's weights byte for byte (runs/htr/jev-all/output/checkpoint-45486), with the
# config that names the architecture vLLM loads (Qwen3_5ForConditionalGeneration; the checkpoint's own names
# Qwen3_5ForSequenceClassification, which this vLLM builds without the vision tower: "no module named 'visual'").
MODEL = "runs/htr/final/hub/diffu-minicpm-ocr-htr-jev"
PAIRS = Path("/mnt/scratch/gabriel/htr/quality/jev_pairs.tsv")
app = typer.Typer(add_completion=False)


@app.command()
def prepare(out: Path, every: int = 22, workers: int = 16) -> None:
    """Cut and draw the lines of every EVERY-th calibration scan; other scans' lines for the warm-up."""
    from concurrent.futures import ProcessPoolExecutor

    from diffu_htr_train.jev.score import _prompts

    out.mkdir(parents=True, exist_ok=True)
    pairs = [tuple(line.split("\t")) for line in PAIRS.read_text(encoding="utf-8").split("\n") if line.strip()]
    timed, warm = pairs[::every], pairs[every // 2 :: every * 28]
    start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        made = list(pool.map(_prompts, timed))
        warm_made = list(pool.map(_prompts, warm))
    prompts, scan = [], []
    for image, scan_prompts in made:
        for prompt in scan_prompts or []:
            prompts.append(prompt)
            scan.append(Path(image).stem)
    warm_prompts = [prompt for _, scan_prompts in warm_made for prompt in scan_prompts or []]
    with (out / "prompts.pkl").open("wb") as file:
        pickle.dump({"prompts": prompts, "scan": scan, "warm": warm_prompts}, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"{len(timed)} scans, {len(prompts)} lines to time; {len(warm)} scans, {len(warm_prompts)} lines to warm up; "
        f"cut and drawn in {time.time() - start:.0f} s by {workers} processes; "
        f"{(out / 'prompts.pkl').stat().st_size / 1e6:.0f} MB",
        flush=True,
    )


@app.command()
def run(
    out: Path,
    tag: str,
    renderer: int = 1,
    cache_gb: Annotated[float | None, typer.Option(help="vLLM's processor cache; unset is its default")] = None,
    batched_tokens: int | None = None,
    seqs: int | None = None,
    min_pixels: int | None = None,
    memory: float = 0.3,
    go: Path | None = None,
    limit: int | None = None,
) -> None:
    """Score the prepared lines with one setting; print lines a second and write the scores."""
    from vllm import LLM, PoolingParams

    from diffu_htr_train.jev.score import match_score

    with (out / "prompts.pkl").open("rb") as file:
        data = pickle.load(file)  # noqa: S301 (our own file)
    prompts, warm = data["prompts"][:limit], data["warm"]
    settings: dict[str, object] = {"renderer_num_workers": renderer, "gpu_memory_utilization": memory}
    if cache_gb is not None:
        settings["mm_processor_cache_gb"] = cache_gb
    if batched_tokens is not None:
        settings["max_num_batched_tokens"] = batched_tokens
    if seqs is not None:
        settings["max_num_seqs"] = seqs
    if min_pixels is not None:
        settings["mm_processor_kwargs"] = {"min_pixels": min_pixels}
    start = time.time()
    jev = LLM(
        model=MODEL,
        runner="pooling",
        convert="classify",
        hf_overrides={"num_labels": 2},
        limit_mm_per_prompt={"image": 2},
        **settings,
    )
    loaded = time.time() - start
    params = PoolingParams(use_activation=False)
    start = time.time()
    jev.classify(warm, pooling_params=params, use_tqdm=False)
    warmed = time.time() - start
    print("READY", flush=True)
    while go is not None and not go.exists():
        time.sleep(0.2)
    with (out / f"{tag}.gpu.csv").open("w") as samples:
        sampler = subprocess.Popen(  # noqa: S603
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                "2",
                "-lms",
                "500",
            ],  # noqa: S607
            stdout=samples,
        )
        start = time.time()
        outputs = jev.classify(prompts, pooling_params=params, use_tqdm=False)
        end = time.time()
        sampler.terminate()
        sampler.wait()
    scores = [match_score(*output.outputs.probs[:2]) for output in outputs]
    rows = [row.split(",") for row in (out / f"{tag}.gpu.csv").read_text().split("\n") if row.strip()][2:]
    busy = sum(float(row[0]) for row in rows) / max(1, len(rows))
    held = max((float(row[1]) for row in rows), default=0.0)
    (out / f"{tag}.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "settings": settings,
                "scores": scores,
                "scan": data["scan"][:limit],
                "start": start,
                "end": end,
            }
        ),
        encoding="utf-8",
    )
    print(
        f"RESULT {len(prompts)} lines in {end - start:.1f} s = {len(prompts) / (end - start):.0f} lines a second; "
        f"card busy {busy:.0f} % (mean of {len(rows)} samples), {held / 1024:.1f} GiB held; "
        f"engine up in {loaded:.0f} s, warm-up of {len(warm)} lines {warmed:.0f} s; settings {settings}",
        flush=True,
    )


@app.command()
def compare(out: Path, base: str, tags: list[str]) -> None:
    """Each TAG's scores against BASE's on the same lines."""
    reference = json.loads((out / f"{base}.json").read_text(encoding="utf-8"))
    ref, scan = reference["scores"], reference["scan"]

    def low_share(scores: list[float]) -> dict[str, float]:
        lines: dict[str, list[float]] = {}
        for name, score in zip(scan, scores, strict=False):
            lines.setdefault(name, []).append(score)
        return {name: sum(s < 0.5 for s in values) / len(values) for name, values in lines.items()}

    ref_low = low_share(ref)
    for tag in tags:
        path = out / f"{tag}.json"
        if not path.exists():
            print(f"{tag}: no scores")
            continue
        scores = json.loads(path.read_text(encoding="utf-8"))["scores"]
        n = min(len(ref), len(scores))
        differences = sorted(abs(a - b) for a, b in zip(ref[:n], scores[:n], strict=True))
        flips = sum((a < 0.5) != (b < 0.5) for a, b in zip(ref[:n], scores[:n], strict=True))
        low = low_share(scores)
        scans = [name for name in ref_low if name in low]
        gap = sorted(abs(ref_low[name] - low[name]) for name in scans)
        print(
            f"{tag} against {base}, {n} lines: largest difference {differences[-1]:.4f}, median {differences[n // 2]:.5f}, "
            f"99th percentile {differences[99 * n // 100]:.4f}; lines that change side at 0.5: {flips} ({flips / n:.2%}); "
            f"low lines {sum(s < 0.5 for s in scores[:n]) / n:.1%} against {sum(s < 0.5 for s in ref[:n]) / n:.1%}; "
            f"a scan's share of low lines differs by {sum(gap) / len(gap):.3f} on average, {gap[-1]:.3f} at most ({len(scans)} scans)"
        )


if __name__ == "__main__":
    app()
