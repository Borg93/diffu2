"""The language of every pool scan's text as columns of scans.lance: `language`, `language_p` (CURATION E64).

    uv run --with lingua-language-detector diffu-curate columns language detect OUT_DIR [WORKERS]
    flock runs/htr/curate/scans.lock uv run diffu-curate columns language join OUT_DIR

The text is the old label's (every scan has one; the reader has read only a part of the pools), its first 2,000
characters, named by lingua among the languages the archives hold. A scan with under 100 characters of text gets no
language. Parquet parts of 50,000 scans in OUT_DIR, resumable; `join` adds the columns (run alone on the table).
lingua is not a dependency of the package: ``detect`` runs with it added (``uv run --with``).
"""

from __future__ import annotations

import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq

from diffu_curate.alto import read_alto
from diffu_curate.settings import CurateSettings
from diffu_curate.table import add_features

PART = 50_000
MIN_CHARS = 100  # fewer characters of text and a scan gets no language
READ = 2000  # characters of a scan's text the language is named from
ROWS = pa.schema([("image", pa.utf8()), ("language", pa.utf8()), ("language_p", pa.float32())])


@cache
def _detector():
    from lingua import Language, LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_languages(
        Language.SWEDISH,
        Language.GERMAN,
        Language.LATIN,
        Language.DUTCH,
        Language.FRENCH,
        Language.FINNISH,
        Language.DANISH,
        Language.ENGLISH,
    ).build()


def named(text: str) -> tuple[str | None, float | None]:
    """The language of ``text`` and lingua's confidence in it; (None, None) for too little text."""
    if len(text) < MIN_CHARS:
        return None, None
    best = _detector().compute_language_confidence_values(text[:READ])[0]
    return best.language.name.lower(), float(best.value)


def _one(pair: tuple[str, str]) -> tuple[str, str | None, float | None]:
    image, labels = pair
    try:
        text = " ".join(line.text for line in read_alto(Path(labels)).lines)
    except (OSError, ValueError, SyntaxError):
        return image, None, None
    return (image, *named(text))


def detect_languages(home: Path, out: Path, workers: int = 24) -> None:
    """Name the language of every pool scan with labelled lines in ``home/scans.lance`` not yet in a part of ``out``,
    in an order shuffled once, a part of :data:`PART` scans at a time."""
    out.mkdir(parents=True, exist_ok=True)
    settings = CurateSettings()
    rows = (
        lance.dataset(str(home / "scans.lance"))
        .to_table(columns=["image", "pool", "scan"], filter="pool != 'gt' AND lines > 0")
        .to_pylist()
    )
    random.Random(0).shuffle(rows)
    done = {
        image
        for part in out.glob("part-*.parquet")
        for image in pq.read_table(part, columns=["image"]).column("image").to_pylist()
    }
    todo = [
        (row["image"], str(settings.pool(row["pool"]).label_file(row["scan"])))
        for row in rows
        if row["image"] not in done
    ]
    print(len(rows), "scans;", len(done), "done before;", len(todo), "to do", flush=True)
    start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for at in range(0, len(todo), PART):
            got = list(pool.map(_one, todo[at : at + PART], chunksize=200))
            part = out / f"part-{time.time_ns()}.parquet"
            table = pa.table(
                {"image": [g[0] for g in got], "language": [g[1] for g in got], "language_p": [g[2] for g in got]},
                schema=ROWS,
            )
            pq.write_table(table, part.with_suffix(".unfinished"))
            part.with_suffix(".unfinished").replace(part)
            print(
                f"{at + len(got)} of {len(todo)}, {(at + len(got)) / (time.time() - start):.0f} scans a second",
                flush=True,
            )
    print("done", flush=True)


def join_languages(home: Path, out: Path) -> None:
    """Join the parts of ``out`` to ``home/scans.lance`` and say what share of the pool scans is in which language."""
    out.mkdir(parents=True, exist_ok=True)
    features = pa.concat_tables([pq.read_table(part) for part in sorted(out.glob("part-*.parquet"))])
    print(f"{add_features(home / 'scans.lance', features):,} of {len(features):,} matched in scans.lance")
    held = (
        lance.dataset(str(home / "scans.lance"))
        .to_table(columns=["language"], filter="pool != 'gt' AND language IS NOT NULL")
        .to_pandas()
    )
    print(len(held), "pool scans with a language:", (held.language.value_counts() / len(held)).round(4).to_dict())
