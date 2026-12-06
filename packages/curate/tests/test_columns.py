"""The scan table's column steps on a tiny curation folder: marks, Jev's scores, the heads, the ledger."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
from typer.testing import CliRunner

from diffu_curate.cli import app
from diffu_curate.columns.heads import scores
from diffu_curate.columns.marks import hand_marks
from diffu_curate.columns.state import WANTED


def marks_table(path: Path, rows: list[tuple[str, str, int]]) -> None:
    """A marks table: image, mark, and when it was marked (seconds after an hour)."""
    when = [datetime(2026, 11, 20, 12, 0, second, tzinfo=UTC) for _, _, second in rows]
    lance.write_dataset(
        pa.table(
            {
                "image": [image for image, _, _ in rows],
                "mark": [mark for _, mark, _ in rows],
                "marked_at": pa.array(when, pa.timestamp("s", tz="UTC")),
            }
        ),
        str(path),
    )


def scans_table(home: Path) -> Path:
    table = home / "scans.lance"
    lance.write_dataset(pa.table({"image": ["a.jpg", "b.jpg", "c.jpg"], "pool": ["svea", "svea", "gt"]}), str(table))
    return table


def test_hand_marks_take_the_latest_mark_and_the_fold_marks_over_the_bulk_marks(tmp_path: Path) -> None:
    marks_table(tmp_path / "cut_marks.lance", [("a.jpg", "no_cut", 1), ("a.jpg", "single", 2), ("b.jpg", "odd", 1)])
    marks_table(tmp_path / "region_marks.lance", [("c.jpg", "not_a_page", 1)])
    marks_table(tmp_path / "fold_marks.lance", [("b.jpg", "fold", 1), ("c.jpg", "unsure", 2)])

    mark = hand_marks(tmp_path)

    assert mark.to_dict() == {"a.jpg": "single", "b.jpg": "cut", "c.jpg": "not_a_page"}


def test_jev_joins_the_last_score_of_each_scan_and_leaves_the_others_null(tmp_path: Path) -> None:
    table = scans_table(tmp_path)
    scores_dir = tmp_path / "jev/scores"
    scores_dir.mkdir(parents=True)
    rows = [
        {"image": "a.jpg", "mean": 0.5, "low": 0.25, "worst": 0.1, "lines": 4},
        {"image": "a.jpg", "mean": 0.75, "low": 0.0, "worst": 0.5, "lines": 8},
        {"image": "z.jpg", "mean": 0.9, "low": 0.0, "worst": 0.9, "lines": 2},
    ]
    (scores_dir / "part-0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = CliRunner().invoke(app, ["columns", "jev", "--home", str(tmp_path)])

    assert result.exit_code == 0, result.output
    held = lance.dataset(str(table)).to_table(columns=["image", "jev_page", "jev_lines"]).to_pylist()
    assert held == [
        {"image": "a.jpg", "jev_page": 0.75, "jev_lines": 8},
        {"image": "b.jpg", "jev_page": None, "jev_lines": None},
        {"image": "c.jpg", "jev_page": None, "jev_lines": None},
    ]


def test_state_counts_the_pool_scans_with_a_value_and_names_a_missing_column(tmp_path: Path) -> None:
    table = scans_table(tmp_path)
    lance.write_dataset(
        pa.table(
            {
                "image": ["a.jpg", "b.jpg", "c.jpg"],
                "pool": ["svea", "svea", "gt"],
                "language": ["swedish", None, "latin"],
            }
        ),
        str(table),
        mode="overwrite",
    )

    result = CliRunner().invoke(app, ["columns", "state", "--home", str(tmp_path)])

    lines = {line.split(" | ")[0]: line for line in result.output.split("\n") if line.startswith("| `")}
    assert result.exit_code == 0, result.output
    assert "Pool scans with a value (of 2)" in result.output
    assert len(lines) == len(WANTED)
    assert "| 1 |" in lines["| `language`"]
    assert "**missing**" in lines["| `jev_page`"]


def test_a_two_class_head_scores_both_classes_and_a_wider_one_sums_to_one(tmp_path: Path) -> None:
    X = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    np.savez(
        tmp_path / "table.npz",
        classes=np.array(["running_text", "table"]),
        coef=np.array([[4.0, -4.0]]),
        intercept=np.zeros(1),
    )
    np.savez(tmp_path / "kind.npz", classes=np.array(["a", "b", "c"]), coef=np.eye(3, 2) * 3, intercept=np.zeros(3))

    classes, p = scores(tmp_path, "table", X)
    _, wide = scores(tmp_path, "kind", X)

    assert list(classes) == ["running_text", "table"]
    assert p[0, 1] > 0.9 and p[1, 1] < 0.1
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(wide.sum(axis=1), 1.0, rtol=1e-6)
    assert wide.argmax(axis=1).tolist() == [0, 1]
