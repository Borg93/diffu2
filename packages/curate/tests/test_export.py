"""A training set written from its recipe: the filter, the draw by the seed, and what is left out and counted."""

from __future__ import annotations

import json
from pathlib import Path

import lance
import pyarrow as pa
import pytest

from diffu_curate.export import NEMOTRON_PROMPT, Exported, Recipe, export_set


def page_table(folder: Path, pages: int = 40) -> Path:
    """A page table of ``pages`` rows tagged ``v1``: page 0 has no answer, page 1 no image file, odd pages disagree."""
    images = folder / "images"
    images.mkdir()
    names = [f"p{k:02d}" for k in range(pages)]
    for k, name in enumerate(names):
        if k != 1:
            (images / f"{name}.jpg").write_bytes(b"jpg")
    table = folder / "pages.lance"
    held = lance.write_dataset(
        pa.table(
            {
                "page": names,
                "target": [None if k == 0 else f"text of {name}" for k, name in enumerate(names)],
                "page_image": [str(images / f"{name}.jpg") for name in names],
                "volume": ["v"] * pages,
                "scan": [f"s{k // 2}" for k in range(pages)],
                "side": ["whole" if k == 2 else ("left", "right")[k % 2] for k in range(pages)],
                "set": ["pool"] * pages,
                "read_disagreement": [0.05 if k % 2 == 0 else 0.5 for k in range(pages)],
            }
        ),
        str(table),
    )
    held.tags.create("v1", held.version)
    return table


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def test_export_writes_the_pages_the_filter_keeps_and_counts_those_left_out(tmp_path: Path) -> None:
    table = page_table(tmp_path)
    out = tmp_path / "set"

    done = export_set(Recipe(table=table, tag="v1", filter="read_disagreement < 0.1 OR page = 'p01'"), out)

    samples, metas = lines(out / "pages.jsonl"), lines(out / "pages.meta.jsonl")
    assert (done.matched, done.drawn, done.written, done.no_image) == (20, 20, 19, 1)  # p00 has no answer
    assert [meta["id"] for meta in metas] == [f"p{k:02d}" for k in range(2, 40, 2)]
    assert samples[0] == {
        "messages": [
            {"role": "user", "content": NEMOTRON_PROMPT},
            {"role": "assistant", "content": "text of p02"},
        ],
        "images": [str(tmp_path / "images" / "p02.jpg")],
    }
    assert metas[0] == {
        "id": "p02", "source": "real", "volume": "v", "scan": "s1", "side": None, "split": "train", "set": "pool"
    }  # fmt: skip
    assert Exported.model_validate_json((out / "recipe.json").read_text(encoding="utf-8")) == done


def test_a_larger_draw_by_the_same_seed_keeps_every_page_of_a_smaller_one(tmp_path: Path) -> None:
    table = page_table(tmp_path)
    recipe = Recipe(table=table, tag="v1", filter="read_disagreement < 0.1", size=5)

    export_set(recipe, tmp_path / "five")
    export_set(recipe.model_copy(update={"size": 12}), tmp_path / "twelve")
    export_set(recipe.model_copy(update={"seed": 1}), tmp_path / "other")

    five, twelve, other = (
        {meta["id"] for meta in lines(tmp_path / name / "pages.meta.jsonl")} for name in ("five", "twelve", "other")
    )
    assert len(five) == 5 and len(twelve) == 12 and five < twelve
    assert other != five


def test_export_reads_the_tagged_version_and_refuses_a_folder_that_holds_a_set(tmp_path: Path) -> None:
    table = page_table(tmp_path)
    recipe = Recipe(table=table, tag="v1", filter="page = 'p39'")
    lance.dataset(str(table)).delete("page = 'p39'")  # a later version of the table: the tag still names the first

    assert export_set(recipe, tmp_path / "set").written == 1
    with pytest.raises(FileExistsError):
        export_set(recipe, tmp_path / "set")
    with pytest.raises(ValueError, match="no tag 'v2'"):
        export_set(recipe.model_copy(update={"tag": "v2"}), tmp_path / "later")
    with pytest.raises(ValueError, match="no page"):  # v2 is the version without p39
        export_set(recipe.model_copy(update={"tag": "v2"}), tmp_path / "later", tag_latest=True)
    assert not (tmp_path / "later" / "pages.jsonl").exists()
