"""What a soak run left (sglang_soak.sh): the pages, their seconds over the run, the read-back, the cards' and the
processes' memory at the run's start and end, and the table in the store.

    uv run --package diffu-runner python runs/htr/sglang_soak_report.py TABLE_DIR FILES_STEM SECONDS

``TABLE_DIR`` is the run's ``--out`` (a path or an address in the store), ``FILES_STEM`` the stem of the files the
script wrote beside its log (``.gpu.csv``, ``.memory.csv``), ``SECONDS`` how long diffu-run took.
"""

import statistics
import sys
from pathlib import Path

import lance

from diffu_runner.place import at
from diffu_runner.table import PAGES


def median(values: list[float]) -> str:
    return f"{statistics.median(values):.1f}" if values else "none"


def main() -> None:
    out, stem, took = sys.argv[1], sys.argv[2], float(sys.argv[3])
    table = lance.dataset(at(out, PAGES))
    rows = table.to_table(columns=["id", "seconds", "error", "lines", "unclear_lines"]).to_pylist()
    drawn = [row for row in rows if row["error"] is None]
    failed = [row for row in rows if row["error"] is not None]
    print(f"{len(rows)} rows: {len(drawn)} drawn, {len(failed)} failed; {len(drawn) / took * 3600:.0f} pages an hour")
    for row in failed[:5]:
        print(f"  failed {row['id']}: {row['error'][:200]}")
    seconds = [row["seconds"] for row in drawn]  # in the table's order, which is the order the pages were committed in
    parts = [seconds[k : k + 100] for k in range(0, len(seconds), 100)]
    print("seconds a page, the median of each hundred in turn: " + " ".join(median(part) for part in parts))
    if seconds:
        ranked = sorted(seconds)
        print(f"seconds a page: median {median(seconds)}, the slowest tenth from {ranked[int(len(ranked) * 0.9)]:.1f}")
    cers = [line["cer"] for row in drawn for line in row["lines"] or [] if line["cer"] is not None]
    if cers:
        unclear = sum(row["unclear_lines"] or 0 for row in drawn)
        print(f"read back: {len(cers)} lines, mean CER {statistics.mean(cers):.4f}; {unclear} lines unclear")
    print(f"the table: version {table.version}, {len(table.get_fragments())} fragments")

    cards: dict[str, list[tuple[float, float]]] = {}
    for line in Path(f"{stem}.gpu.csv").read_text(encoding="utf-8").split("\n"):
        part = [value.strip() for value in line.split(",")]
        if len(part) == 4:
            cards.setdefault(part[1], []).append((float(part[2]), float(part[3])))
    for card, values in sorted(cards.items()):
        tenth = max(1, len(values) // 10)
        first, last = values[tenth : 2 * tenth] or values, values[-tenth:]
        print(
            f"GPU {card}: busy {statistics.mean(v[0] for v in values):.0f} % over the run; memory "
            f"{statistics.mean(v[1] for v in first) / 1024:.1f} GiB in its second tenth, "
            f"{statistics.mean(v[1] for v in last) / 1024:.1f} GiB in its last, at most {max(v[1] for v in values) / 1024:.1f}"
        )
    held: dict[str, list[str]] = {}
    for line in Path(f"{stem}.memory.csv").read_text(encoding="utf-8").split("\n"):
        part = line.split(",", 2)
        if len(part) == 3:
            held.setdefault(part[1], []).append(part[2].split(" / ")[0])
    for name, values in sorted(held.items()):
        print(f"memory of {name}: {values[0]} at the first look, {values[-1]} at the last ({len(values)} looks)")


if __name__ == "__main__":
    main()
