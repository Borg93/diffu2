"""A training set written from its recipe: the JSON-lines file a trainer reads, made from the page table once a run.

A training set is a recipe, not a copy: the page table, a **tag** of it (a tagged version is never cleaned away), a
**filter**, a **seed** and a **size**. :func:`export_set` reads the tagged version, keeps the rows the filter keeps
that have an answer, draws ``size`` of them by the seed and writes

- ``pages.jsonl``: a sample a line, as the chat trainers read it (the prompt, the answer, the page image's path);
- ``pages.meta.jsonl``: the sample's page a line (:class:`~diffu_page.data.reader_pages.SampleMeta`, and its set);
- ``recipe.json``: the recipe, the version the tag named, and how many rows matched, were drawn and were written.

The draw is by a hash of the seed and the page's id, so a page's place in it does not depend on the other pages: a
larger size keeps every page of a smaller one, and a filter that keeps more pages leaves the order of the others as it
was. The samples are written in the table's order (a trainer shuffles).

The page images are the files the table points at (``page_image``); they are not copied or cut again.
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import lance
from pydantic import BaseModel, Field

NEMOTRON_PROMPT = "<image></s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
META = ("volume", "scan", "side", "set")  # columns a sample's meta is read from, where the table holds them
WHOLE = "whole"  # the side of a page that is its scan whole: no side in the meta
BATCH = 20_000  # rows read at a time


class Recipe(BaseModel):
    """A training set: the page ``table``, the ``tag`` of the version to read, the ``filter`` (Lance SQL) its pages
    pass, and the ``size`` drawn of them by ``seed`` (None: all). ``answer`` names the column a sample is answered
    with (the old label's target, or a reader's raw reading once it is a column), ``image`` the column with the page
    image's path, ``prompt`` what the sample asks."""

    table: Path
    tag: str
    filter: str
    seed: int = 0
    size: int | None = Field(default=None, ge=1)
    answer: str = "target"
    image: str = "page_image"
    prompt: str = NEMOTRON_PROMPT


class Exported(BaseModel):
    """What an export wrote: its recipe, the table version its tag named, the rows the filter kept (``matched``), the
    rows drawn of them, the samples written, the rows left out because their image file is not there, and when."""

    recipe: Recipe
    version: int
    matched: int
    drawn: int
    written: int
    no_image: int
    when: datetime


def _rank(seed: int, page: str) -> bytes:
    return hashlib.sha256(f"{seed}:{page}".encode()).digest()


def tagged(table: Path, tag: str, *, tag_latest: bool = False) -> lance.LanceDataset:
    """The version of ``table`` that ``tag`` names. With ``tag_latest`` a tag the table does not hold is first given
    to its latest version.

    Raises:
        ValueError: If the table holds no such tag and ``tag_latest`` is not set.
    """
    latest = lance.dataset(str(table))
    if tag not in latest.tags.list():
        if not tag_latest:
            raise ValueError(
                f"{table} holds no tag {tag!r}: name one of {sorted(latest.tags.list())} or tag the latest"
            )
        latest.tags.create(tag, latest.version)
    return lance.dataset(str(table), version=tag)


def _rows(pages: lance.LanceDataset, columns: list[str], where: str) -> Iterator[dict[str, object]]:
    for batch in pages.scanner(columns=columns, filter=where, batch_size=BATCH).to_batches():
        yield from batch.to_pylist()


def export_set(recipe: Recipe, out: Path, *, tag_latest: bool = False) -> Exported:
    """Write ``recipe``'s training set into the folder ``out`` (the module's docstring) and return what was written.

    Raises:
        FileExistsError: If ``out`` already holds a set: an export is made once, a changed recipe gets a new folder.
        ValueError: If the table holds no such tag (:func:`tagged`), lacks a column the recipe names, or no page
            passes the filter (a column named like an SQL word, ``set``, goes between backticks).
    """
    if (out / "pages.jsonl").exists():
        raise FileExistsError(f"{out} already holds a set (pages.jsonl)")
    pages = tagged(recipe.table, recipe.tag, tag_latest=tag_latest)
    missing = [name for name in ("page", recipe.answer, recipe.image) if name not in pages.schema.names]
    if missing:
        raise ValueError(f"{recipe.table} at {recipe.tag!r} has no column {', '.join(missing)}")
    where = f"({recipe.filter}) AND {recipe.answer} IS NOT NULL AND {recipe.answer} != ''"
    matched = pages.count_rows(filter=where)
    if matched == 0:
        raise ValueError(f"no page of {recipe.table} at {recipe.tag!r} passes the filter and has an answer: {where}")
    drawn: set[str] | None = None
    if recipe.size is not None and recipe.size < matched:
        ids = (str(row["page"]) for row in _rows(pages, ["page"], where))
        drawn = set(heapq.nsmallest(recipe.size, ids, key=lambda page: _rank(recipe.seed, page)))
    columns = ["page", recipe.answer, recipe.image, *(name for name in META if name in pages.schema.names)]
    out.mkdir(parents=True, exist_ok=True)
    written = no_image = 0
    with (
        open(out / "pages.jsonl", "w", encoding="utf-8") as samples,
        open(out / "pages.meta.jsonl", "w", encoding="utf-8") as metas,
    ):
        for row in _rows(pages, columns, where):
            if drawn is not None and row["page"] not in drawn:
                continue
            image = str(row[recipe.image] or "")
            if not image or not Path(image).is_file():
                no_image += 1
                continue
            messages = [
                {"role": "user", "content": recipe.prompt},
                {"role": "assistant", "content": row[recipe.answer]},
            ]
            samples.write(json.dumps({"messages": messages, "images": [image]}, ensure_ascii=False) + "\n")
            side = row.get("side")
            meta = {
                "id": row["page"],
                "source": "real",
                "volume": row.get("volume") or "",
                "scan": row.get("scan") or "",
                "side": None if side == WHOLE else side,
                "split": "train",
                "set": row.get("set"),
            }
            metas.write(json.dumps(meta, ensure_ascii=False) + "\n")
            written += 1
    exported = Exported(
        recipe=recipe,
        version=pages.version,
        matched=matched,
        drawn=matched if drawn is None else len(drawn),
        written=written,
        no_image=no_image,
        when=datetime.now(UTC),
    )
    (out / "recipe.json").write_text(exported.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return exported
