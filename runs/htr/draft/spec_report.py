"""The draft sweep's reads, judged as specbench (github.com/merveenoyan/specbench, 24f860d) judges a sweep.

Reads ``reads_<draft>_k<K>_c<C>.jsonl`` (speed_bench.py's rows) and ``speed.jsonl`` from one folder. For each
(draft, drafted tokens, pages in flight) it prints and writes ``report.jsonl``:

- speed, and the speed-up against no draft at the same pages in flight, over the pages that stopped in both runs
  (specbench's matched-sample speed-up);
- accuracy: pooled CER of the plain text (``checkpoint_cer.page_text``) on the scored test pages;
- sameness at temperature 0 against no draft at the same pages in flight: pages with the identical answer, the mean
  share of the longer answer that both begin with, pages whose stop reason differs, mean |token difference|;
- pages caught in a loop (specbench: an answer of 200 characters or more whose word 8-grams repeat 35 % or more);
- at one page in flight (SPEC_PER_PAGE=1): accepted tokens a draft pooled and the mean of the pages' own figures,
  pages with no draft at all (specbench's "silent fallback"), and the spread over pages (10th, 50th, 90th percentile).

    uv run python runs/htr/draft/spec_report.py RUN_DIR [TRUTH.jsonl]
"""

import json
import re
import statistics
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from diffu_htr_train.nemotron_parse.checkpoint_cer import page_text

PARTIAL = {"e6e45ddcae8c_right", "4c7c6e97ab16_left"}  # truth holds part of the page only
NAME = re.compile(r"^reads_(?P<draft>.+)_k(?P<k>\d+)_c(?P<c>\d+)\.jsonl$")


def rows_of(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip())}


def clean(raw: str) -> str:
    return raw.replace("</s>", "").replace("<s>", "").replace("<pad>", "")


def repetition(text: str, n: int = 8) -> float:
    words = text.split()
    total = len(words) - n + 1
    return 0.0 if total <= 0 else 1.0 - len({tuple(words[i : i + n]) for i in range(total)}) / total


def prefix_share(a: str, b: str) -> float:
    if a == b:
        return 1.0
    longest, shortest = max(len(a), len(b)), min(len(a), len(b))
    same = next((i for i in range(shortest) if a[i] != b[i]), shortest)
    return same / longest


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def main() -> None:
    run = Path(sys.argv[1])
    truth_path = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/htr/test_read_old_pipeline/pages.jsonl")
    truth = {
        r["id"]: page_text(r["text"])
        for r in (json.loads(line) for line in truth_path.read_text("utf-8").split("\n") if line.strip())
        if r["id"] not in PARTIAL and page_text(r["text"])
    }
    runs = {}
    for path in sorted(run.glob("reads_*_k*_c*.jsonl")):
        match = NAME.match(path.name)
        if match:
            runs[(match["draft"], int(match["k"]), int(match["c"]))] = rows_of(path)
    bases = {c: rows for (_, k, c), rows in runs.items() if k == 0}
    out = []
    for (draft, k, c), rows in sorted(
        runs.items(), key=lambda item: (item[0][2], item[0][0] != "none", item[0][0], item[0][1])
    ):
        texts = {pid: clean(r["raw"]) for pid, r in rows.items()}
        errors = sum(Levenshtein.distance(page_text(texts[pid]), ref) for pid, ref in truth.items() if pid in texts)
        chars = sum(len(ref) for pid, ref in truth.items() if pid in texts)
        loops = sum(len(t) >= 200 and repetition(t) >= 0.35 for t in texts.values())
        row = {
            "draft": draft,
            "k": k,
            "c": c,
            "pages": len(rows),
            "cer": round(100 * errors / chars, 2),
            "scored": sum(pid in texts for pid in truth),
            "not_stopped": sum(r["finish"] != "stop" for r in rows.values()),
            "loops": loops,
        }
        base = bases.get(c)
        if base is not None and k > 0:
            both = [
                pid for pid in rows if pid in base and rows[pid]["finish"] == "stop" and base[pid]["finish"] == "stop"
            ]
            # matched speed-up: output tokens a second over the pages that stopped in both runs (pooled), as specbench's
            # pooled_speedup_vs_baseline; at more than one page in flight a page's seconds include queueing, so the
            # pages-a-second ratio of speed.jsonl is the figure that counts there
            tps = lambda rs: sum(r["tokens"] for r in rs) / sum(r["seconds"] for r in rs)  # noqa: E731
            row["matched_pages"] = len(both)
            row["matched_speedup"] = round(tps([rows[p] for p in both]) / tps([base[p] for p in both]), 3)
            same = [pid for pid in rows if pid in base]
            row["identical"] = sum(clean(base[p]["raw"]) == texts[p] for p in same)
            row["prefix_share"] = round(statistics.mean(prefix_share(clean(base[p]["raw"]), texts[p]) for p in same), 4)
            row["finish_differs"] = sum(base[p]["finish"] != rows[p]["finish"] for p in same)
            row["mean_abs_token_delta"] = round(
                statistics.mean(abs(base[p]["tokens"] - rows[p]["tokens"]) for p in same), 1
            )
        if k > 0 and all("drafts" in r for r in rows.values()):
            drafts = sum(r["drafts"] for r in rows.values())
            accepted = sum(r["accepted_tokens"] for r in rows.values())
            per_page = [r["accepted_tokens"] / r["drafts"] for r in rows.values() if r["drafts"]]
            row.update(
                {
                    "accepted_per_draft": round(accepted / drafts, 2),
                    "mean_page_accepted": round(statistics.mean(per_page), 2),
                    "pages_no_draft": sum(r["drafts"] == 0 and r["tokens"] > 1 for r in rows.values()),
                    "page_accepted_p10_p50_p90": [round(pct(per_page, q), 2) for q in (0.1, 0.5, 0.9)],
                }
            )
        out.append(row)
        print(json.dumps(row, ensure_ascii=False))
    (run / "report.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "utf-8")


if __name__ == "__main__":
    main()
