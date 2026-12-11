"""``diffu-curate columns``: the steps that fill the scan table's columns, each run from the repository's root.

``--home`` names the curation's folder (``runs/htr/curate``): its scans.lance is the table a step joins to, and the
step's other inputs and outputs lie in it as the module of the step says.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from diffu_curate.columns import CURATE

app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True, help="The steps that fill the scan table's columns.")
heads_app = typer.Typer(no_args_is_help=True, help="The heads on the patch vectors and their columns (E40).")
language_app = typer.Typer(no_args_is_help=True, help="The language of every pool scan's text (E64).")
app.add_typer(heads_app, name="heads")
app.add_typer(language_app, name="language")
err_console = Console(stderr=True)

Home = Annotated[Path, typer.Option(help="the curation's folder, which holds scans.lance")]


@app.command()
def state(home: Home = CURATE) -> None:
    """Where each column asked for stands: how many pool scans hold a value, and what makes it."""
    from diffu_curate.columns.state import column_state

    for line in column_state(home / "scans.lance"):
        print(line)


@app.command()
def embed(
    out: Annotated[Path, typer.Argument(help="the folder of Parquet parts, added to")],
    shard: Annotated[int, typer.Argument(help="this process's shard")],
    shards: Annotated[int, typer.Argument(help="how many shards the scans are split over")],
    limit: Annotated[int | None, typer.Argument(help="at most so many scans (a trial)")] = None,
    images: Annotated[
        Path | None,
        typer.Option(envvar="IMAGES", help="a file of scan paths, one a line, embedded in place of the pools"),
    ] = None,
    device: Annotated[str, typer.Option(envvar="DEVICE", help="cuda, or cpu for a check")] = "cuda",
    workers: Annotated[int, typer.Option(envvar="WORKERS", help="processes reading scans")] = 20,
    home: Home = CURATE,
) -> None:
    """DINOv3 and TIPSv2 vectors and the saturation of every pool scan with labelled lines, as Parquet parts (E40)."""
    from diffu_curate.columns.embed import embed_scans

    embed_scans(out, shard, shards, limit, images, device, workers, home / "scans.lance")


@app.command()
def vectors(
    parts: Annotated[
        list[Path] | None,
        typer.Option("--parts", help="a folder of embed's parts; repeat for more (default: both runs)"),
    ] = None,
    home: Home = CURATE,
) -> None:
    """Join the DINOv3 and TIPSv2 vectors of embed's parts as columns, the table tagged before-vectors first (E40)."""
    from diffu_curate.columns.vectors import PARTS, join_vectors

    try:
        join_vectors(home / "scans.lance", parts or PARTS)
    except ValueError as error:
        err_console.print(f"[bold red]error:[/bold red] {error}")
        raise typer.Exit(code=2) from error


@heads_app.command("fit")
def heads_fit(home: Home = CURATE) -> None:
    """Fit the heads on the 45,000 first described scans and keep them in heads/."""
    from diffu_curate.columns.heads import fit_heads

    fit_heads(home)


@heads_app.command("fit-marks")
def heads_fit_marks(home: Home = CURATE) -> None:
    """Fit the cut class's head alone on every hand mark (vectors from scans.lance)."""
    from diffu_curate.columns.heads import fit_cut_class

    fit_cut_class(home)


@heads_app.command("fit-pca")
def heads_fit_pca(home: Home = CURATE) -> None:
    """Fit the PCA on the first 200,000 scans of the pools' run and keep it in heads/pca.npz."""
    from diffu_curate.columns.heads import fit_pca

    fit_pca(home)


@heads_app.command("check")
def heads_check(home: Home = CURATE) -> None:
    """Report each head with whole volumes held out."""
    from diffu_curate.columns.heads import fit_heads

    fit_heads(home, check=True)


@heads_app.command("apply")
def heads_apply(
    folder: Annotated[
        Path | None, typer.Argument(help="one folder of embed's parts (default: both runs, and E40's)")
    ] = None,
    home: Home = CURATE,
) -> None:
    """Run the heads over every embedded scan and join their columns (run alone on the table)."""
    from diffu_curate.columns.heads import apply_heads

    apply_heads(home, folder)


@heads_app.command("report")
def heads_report(home: Home = CURATE) -> None:
    """What the heads' columns say of the pools."""
    from diffu_curate.columns.heads import report

    report(home)


@language_app.command("detect")
def language_detect(
    out: Annotated[Path, typer.Argument(help="the folder of Parquet parts, added to")],
    workers: Annotated[int, typer.Argument(help="processes reading label files")] = 24,
    home: Home = CURATE,
) -> None:
    """Name the language of every pool scan's old label (lingua: run with ``uv run --with lingua-language-detector``)."""
    from diffu_curate.columns.language import detect_languages

    detect_languages(home, out, workers)


@language_app.command("join")
def language_join(
    out: Annotated[Path, typer.Argument(help="the folder of detect's Parquet parts")],
    home: Home = CURATE,
) -> None:
    """Join the languages as the columns language and language_p (run alone on the table)."""
    from diffu_curate.columns.language import join_languages

    join_languages(home, out)


@app.command()
def marks(home: Home = CURATE) -> None:
    """Join the hand marks, the clicked and the placed folds and the map's clusters as columns (E30)."""
    from diffu_curate.columns.marks import join_marks

    join_marks(home)


@app.command()
def folds(
    workers: Annotated[int, typer.Argument(help="processes placing folds")] = 16,
    pool: Annotated[
        bool, typer.Option("--pool", help="every pool scan the gutter network calls an opening, not the described ones")
    ] = False,
    home: Home = CURATE,
) -> None:
    """Place the fold of every opening not yet placed, appending to folds.lance (E31; resumable)."""
    from diffu_curate.columns.folds import place_folds

    place_folds(home, workers, pool)


@app.command()
def clusters(
    count: Annotated[int, typer.Argument(help="how many clusters")] = 64,
    home: Home = CURATE,
) -> None:
    """K-means on the pca column; join pool_cluster and pool_cluster_name, keep the centres in heads/ (E65)."""
    from diffu_curate.columns.clusters import cluster_scans

    cluster_scans(home, count)


@app.command()
def orientation(
    stem: Annotated[str, typer.Argument(help="the reader set's stem: STEM.jsonl and STEM.meta.jsonl")],
    out: Annotated[Path, typer.Argument(help="the Parquet file written, its parts in a folder beside it")],
    limit: Annotated[int | None, typer.Argument(help="at most so many pages (a trial)")] = None,
    threads: Annotated[int, typer.Option(envvar="THREADS", help="torch's threads")] = 8,
    workers: Annotated[int, typer.Option(envvar="WORKERS", help="processes reading pages")] = 24,
    home: Home = CURATE,
) -> None:
    """Which way up the writing is on every page of a reader set, on the CPU (E58; resumable)."""
    from diffu_curate.columns.orientation import orient_pages

    orient_pages(stem, out, limit, home / "models/orientation.pt", threads, workers)


@app.command("page-checks")
def page_checks(
    built: Annotated[Path, typer.Option(help="where the sets are built (<set>_nemotron/pages.meta.jsonl)")] = Path(
        "/mnt/scratch/gabriel/htr"
    ),
    home: Home = CURATE,
) -> None:
    """Join the page checks gathered per scan: pages_read, read_disagreement, read_looped, turned (E58, E59).

    Run with ``uv run --with rapidfuzz``: a set's reading is scored by prototypes/read_disagreement.py first."""
    from diffu_curate.columns.page_checks import join_page_checks

    join_page_checks(home, built)


@app.command()
def jev(home: Home = CURATE) -> None:
    """Join Jev's scores of the scans scored so far: jev_page, jev_low, jev_worst, jev_lines (E62)."""
    from diffu_curate.columns.jev import join_jev

    join_jev(home)


@app.command()
def quality(
    scores: Annotated[Path, typer.Argument(help="the second scoring's Parquet parts")] = Path(
        "/mnt/scratch/gabriel/htr/quality/scores_v2"
    ),
    home: Home = CURATE,
) -> None:
    """Join KumoTabular's second scoring as quality_bad and quality_cer, the table tagged first (E68, E80)."""
    from diffu_curate.columns.quality import join_quality

    join_quality(home / "scans.lance", scores)


@app.command("page-quality")
def page_quality(
    join: Annotated[
        bool, typer.Option(help="join the scores to train_pages.lance (--no-join: score and print)")
    ] = True,
    out: Annotated[
        Path | None, typer.Option(help="also write the built pages with their scores here (Parquet)")
    ] = None,
    home: Home = CURATE,
) -> None:
    """Score every built page with the page model and join it as page_quality_bad of train_pages.lance (E91).

    Run with ``uv run --with lightgbm``."""
    from diffu_curate.columns.page_quality import score_pages

    built = score_pages(home / "train_pages.lance", home / "scans.lance", join=join)
    if out is not None:
        built.to_parquet(out)


@app.command("vl-describe")
def vl_describe(
    scans: Annotated[Path, typer.Argument(help="JSON lines, a scan a row with at least image")],
    out: Annotated[Path, typer.Argument(help="JSON lines appended to, a row a scan")],
    port: Annotated[str, typer.Argument(help="the served model's port on this machine")] = "8011",
    think: Annotated[bool, typer.Option(envvar="THINK", help="let the model reason before it answers")] = False,
) -> None:
    """The VL model's answers to the fixed form for every scan not yet answered (served by serve_vl.sh)."""
    from functools import partial

    from diffu_curate.columns.vl import describe, run_scans

    run_scans(scans, out, port, partial(describe, think=think), every=50)


@app.command("vl-ask")
def vl_ask(
    scans: Annotated[Path, typer.Argument(help="JSON lines, a scan a row with at least image")],
    out: Annotated[Path, typer.Argument(help="JSON lines appended to, a row a scan")],
    port: Annotated[str, typer.Argument(help="the served model's port on this machine")] = "8011",
) -> None:
    """The second pass: table or running text, and turned writing, each option defined (E19)."""
    from diffu_curate.columns.vl import ask, run_scans

    run_scans(scans, out, port, ask, every=500)
