"""The pretraining tier with our reader's readings as the labels (Gabriel 9 Dec: "Our reader's readings"; E60's
self-training at the size of the HPC lists' tier 1).

    uv run python runs/htr/curate/prototypes/selftrain_tier.py OUT [SIZE]

The pages are the 7 Dec pretraining recipe's (``hpc_1207/pretrain_good/recipe.json``: handwritten running text and
ledgers, no table, ``page_covered >= 0.9``, not turned, not looped, ``quality_bad < 0.2``), taken in the export's own
draw order (tier 1, then tier 2), so the set is tier 1 but for the pages left out below. Each page's label is the raw
answer (boxes, classes and text) of the reader ``nemotron-parse-selftrain-finetune2`` checkpoint-3000 (test CER
6.63 %), which read pools v3 to v5 and read pool_v2 and trusted_v1 again (``pool_read/<set>_selftrain2_vllm.jsonl``
where it exists, else ``<set>_vllm.jsonl``). Left out, and replaced by the next page of the draw: a reading that did
not stop by itself, is empty, or loops (an answer of 200 characters or more whose word 8-grams repeat 35 % or more,
specbench's rule; the recipe's ``read_looped`` judged the older readings of pool_v2 and trusted_v1). Writes
OUT/pages.jsonl, OUT/pages.meta.jsonl (as the tiers, plus ``reading``: the file it came from) and OUT/counts.json.
"""

import json
import sys
from pathlib import Path

READS = Path("runs/htr/curate/pool_read")
TIERS = Path("/mnt/scratch/gabriel/htr/hpc_1207/pretrain_tiers")


def lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line]  # not splitlines: U+0085


def repetition(text: str, n: int = 8) -> float:
    words = text.split()
    total = len(words) - n + 1
    return 0.0 if total <= 0 else 1.0 - len({tuple(words[i : i + n]) for i in range(total)}) / total


def main() -> None:
    out, size = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
    if (out / "pages.jsonl").exists():
        raise FileExistsError(f"{out} holds a set already: give a new folder")
    out.mkdir(parents=True, exist_ok=True)
    metas, samples = [], []
    for tier in ("tier1_500k", "tier2_500k"):
        metas += [json.loads(line) for line in lines(TIERS / tier / "pages.meta.jsonl")]
        samples += [json.loads(line) for line in lines(TIERS / tier / "pages.jsonl")]
    wanted = {meta["set"] for meta in metas}
    pages = {meta["id"] for meta in metas}
    reading: dict[str, tuple[str, str]] = {}
    source: dict[str, str] = {}
    counts: dict[str, object] = {"not stopped": 0, "empty": 0, "loops": 0}
    for name in sorted(wanted):
        newer = READS / f"{name}_selftrain2_vllm.jsonl"
        path = newer if newer.exists() else READS / f"{name}_vllm.jsonl"
        source[name] = path.name
        with path.open(encoding="utf-8", newline="\n") as rows:
            for line in rows:
                if line[8:40].split('"', 1)[0] not in pages:  # '{"id": "<page>", ...': skip the parse
                    continue
                r = json.loads(line)
                reading[r["id"]] = (r.get("finish") or "", r["raw"].strip())
        print(name, "from", path.name, len(reading), "readings so far", flush=True)
    kept = 0
    with (out / "pages.jsonl").open("w", encoding="utf-8") as rows, (out / "pages.meta.jsonl").open("w") as meta_rows:
        for meta, sample in zip(metas, samples, strict=True):
            if kept == size:
                break
            finish, raw = reading.get(meta["id"], ("missing", ""))
            if finish != "stop":
                counts["not stopped"] = int(counts["not stopped"]) + 1
                continue
            if not raw:
                counts["empty"] = int(counts["empty"]) + 1
                continue
            if len(raw) >= 200 and repetition(raw) >= 0.35:
                counts["loops"] = int(counts["loops"]) + 1
                continue
            sample["messages"][1]["content"] = raw
            rows.write(json.dumps(sample, ensure_ascii=False) + "\n")
            meta_rows.write(json.dumps({**meta, "reading": source[meta["set"]]}) + "\n")
            kept += 1
    counts.update(kept=kept, readings=source)
    counts["drawn_to"] = kept + sum(int(counts[k]) for k in ("not stopped", "empty", "loops"))
    (out / "counts.json").write_text(json.dumps(counts, indent=1), "utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
