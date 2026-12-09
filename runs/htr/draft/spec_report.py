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
  pages with no draft at all (specbench's "silent fallback"), and the spread over pages (10th, 50th, 90th percentile),
  and the same by a third of the pages by answer length (short, middle, long by the no-draft answer's tokens);
- the noise floor: no draft at 8 and 64 pages in flight against no draft at one, the same sameness figures (vLLM's
  batching alone moves greedy answers, so a draft's figures are read against this);
- acceptance by draft position at one page in flight (``spec_<draft>_k<K>_c1.txt``: vLLM's per-position counters
  over its drafts);
- memory: the GiB vLLM reports for the weights and for the KV cache (``memory_<draft>_k<K>.txt``); the draft's cost
  is the KV cache it takes from a server held at the same share of the card (specbench: extra VRAM over no draft).

Writes ``report.jsonl``, ``report.md`` (the tables for a model card) and ``sweep.png`` (three small charts).

    uv run --with rapidfuzz --with matplotlib python runs/htr/draft/spec_report.py RUN_DIR [TRUTH.jsonl]
"""

import json
import re
import statistics
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from diffu_htr_train.nemotron_parse.checkpoint_cer import page_text

PARTIAL = {"e6e45ddcae8c_right", "4c7c6e97ab16_left"}  # truth holds part of the page only
POS = re.compile(
    r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\} ([0-9.e+]+)$', re.M
)
DRAFTS = re.compile(r"^vllm:spec_decode_num_drafts_total\{[^}]*\} ([0-9.e+]+)$", re.M)
GIB = re.compile(r"(Model loading took|Available KV cache memory:) ([0-9.]+) GiB")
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


def sameness(base: dict[str, dict], rows: dict[str, dict]) -> dict:
    same = [pid for pid in rows if pid in base]
    return {
        "identical": sum(clean(base[p]["raw"]) == clean(rows[p]["raw"]) for p in same),
        "prefix_share": round(
            statistics.mean(prefix_share(clean(base[p]["raw"]), clean(rows[p]["raw"])) for p in same), 4
        ),
        "finish_differs": sum(base[p]["finish"] != rows[p]["finish"] for p in same),
        "mean_abs_token_delta": round(statistics.mean(abs(base[p]["tokens"] - rows[p]["tokens"]) for p in same), 1),
    }


def acceptance(rows: list[dict]) -> float | None:
    drafts = sum(r["drafts"] for r in rows)
    return round(sum(r["accepted_tokens"] for r in rows) / drafts, 2) if drafts else None


def per_position(path: Path) -> list[float] | None:
    if not path.is_file():
        return None
    text = path.read_text()
    drafts = sum(float(v) for v in DRAFTS.findall(text))
    counts: dict[int, float] = {}
    for position, value in POS.findall(text):
        counts[int(position)] = counts.get(int(position), 0.0) + float(value)
    return [round(counts[i] / drafts, 3) for i in sorted(counts)] if drafts and counts else None


def memory(path: Path) -> dict:
    found: dict[str, list[float]] = {}
    for what, gib in GIB.findall(path.read_text() if path.is_file() else ""):
        found.setdefault(what, []).append(float(gib))
    return {
        "weights_gib": round(sum(found["Model loading took"]), 2) if "Model loading took" in found else None,
        "kv_cache_gib": found["Available KV cache memory:"][-1] if "Available KV cache memory:" in found else None,
    }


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
            row.update(sameness(base, rows))
        elif k == 0 and c != 1 and 1 in bases:
            row.update({f"vs_c1_{key}": value for key, value in sameness(bases[1], rows).items()})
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
            if 1 in bases:
                order = sorted(bases[1], key=lambda pid: bases[1][pid]["tokens"])
                thirds = [
                    order[: len(order) // 3],
                    order[len(order) // 3 : 2 * len(order) // 3],
                    order[2 * len(order) // 3 :],
                ]
                row["accepted_by_length"] = [acceptance([rows[p] for p in part if p in rows]) for part in thirds]
                row["length_thirds_tokens"] = [bases[1][part[-1]]["tokens"] for part in thirds]
        if c == 1:
            row["per_position"] = per_position(run / f"spec_{draft}_k{k}_c1.txt") if k else None
            row.update(memory(run / f"memory_{draft}_k{k}.txt"))
        out.append(row)
    speed = {}
    if (run / "speed.jsonl").is_file():
        for line in (run / "speed.jsonl").read_text("utf-8").split("\n"):
            if line.strip():
                r = json.loads(line)
                speed[(r["draft"], r["k"], r["concurrency"])] = r
    for row in out:
        s_row = speed.get((row["draft"], row["k"], row["c"]))
        base_row = speed.get(("none", 0, row["c"]))
        if s_row:
            row["pages_per_s"], row["median_s"] = s_row["pages_per_s"], s_row["median_s"]
            if base_row and row["k"]:
                row["speedup_pages"] = round(s_row["pages_per_s"] / base_row["pages_per_s"], 2)
        print(json.dumps(row, ensure_ascii=False))
    (run / "report.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "utf-8")
    (run / "report.md").write_text(markdown(out), "utf-8")
    try:
        chart(out, run / "sweep.png")
    except ImportError:
        print("no matplotlib: sweep.png not drawn (uv run --with matplotlib)")


def cell(value, fmt: str = "{}") -> str:
    return "–" if value is None else fmt.format(value)


def same_cell(r: dict) -> str:
    if "identical" in r:
        return f"{r['identical']} of {r['pages']}"
    if "vs_c1_identical" in r:
        return f"{r['vs_c1_identical']} of {r['pages']} (against 1 in flight)"
    return "–"


def markdown(out: list[dict]) -> str:
    lines = []
    for c in sorted({r["c"] for r in out}):
        rows = [r for r in out if r["c"] == c]
        lines += [
            f"**{c} page{'s' if c > 1 else ''} in flight**",
            "",
            "| Draft | Drafted tokens | Pages a second | Speed-up | Accepted a draft | CER % | Identical answers¹ | Loops |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['draft']} | {r['k']} | {cell(r.get('pages_per_s'))} | {cell(r.get('speedup_pages'), '{}×')} | "
                f"{cell(r.get('accepted_per_draft'))} | {r['cer']} | "
                f"{same_cell(r)} | {r['loops']} |"
            )
        lines.append("")
    lines.append(
        "¹ Of the pages, the answers word for word the same as no draft's at the same pages in flight; for no draft at"
        " 8 and 64, the same as no draft's at 1 (vLLM's batching alone): the floor a draft is read against."
    )
    lines.append("")
    base = next((r for r in out if r["draft"] == "none" and r["c"] == 1), None)
    for r in out:
        if base and r["c"] == 1 and r["k"] and r.get("weights_gib") is not None and base.get("weights_gib") is not None:
            lines.append(
                f"Memory, {r['draft']} at {r['k']}: weights {r['weights_gib'] - base['weights_gib']:+.2f} GiB, "
                f"KV cache {r['kv_cache_gib'] - base['kv_cache_gib']:+.2f} GiB against no draft (the server holds 85 % of the card)."
            )
    for r in out:
        if r.get("per_position"):
            lines.append(
                f"Acceptance by position, {r['draft']} at {r['k']}: " + ", ".join(f"{x:.2f}" for x in r["per_position"])
            )
    return "\n".join(lines) + "\n"


def chart(out: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"published": "#257de0", "new": "#f47230"}  # the reference palette's categorical slots 1 and 2
    ink, quiet, grid = "#191919", "#666666", "#e6e6e6"
    one = [r for r in out if r["c"] == 1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=160)
    panels = [
        ("Pages a second, one in flight", "pages_per_s"),
        ("Tokens accepted a draft", "accepted_per_draft"),
    ]
    for ax, (title, key) in zip(axes[:2], panels, strict=True):
        if key == "pages_per_s":
            base = next((r.get(key) for r in one if r["draft"] == "none"), None)
            if base:
                ax.axhline(base, color=quiet, lw=1, ls="--")
                ax.annotate(
                    "no draft",
                    (0, base),
                    xycoords=("axes fraction", "data"),
                    xytext=(4, 4),
                    textcoords="offset points",
                    color=quiet,
                    fontsize=8,
                )
        ends = []
        for draft, colour in colours.items():
            pts = sorted((r["k"], r[key]) for r in one if r["draft"] == draft and r.get(key) is not None)
            if pts:
                ax.plot(
                    *zip(*pts, strict=True), color=colour, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=draft
                )
                ends.append((pts[-1], draft))
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.set_xlabel("drafted tokens", color=quiet, fontsize=8)
        ax.set_xticks(sorted({r["k"] for r in one if r["k"]}) or [0])
        ax.set_ylim(bottom=0)
        # the end labels, spread apart when the lines end close together
        ends.sort(key=lambda end: end[0][1])
        low, high = ax.get_ylim()
        close = len(ends) == 2 and ends[1][0][1] - ends[0][0][1] < 0.06 * (high - low)
        for n, (point, draft) in enumerate(ends):
            shift = (-6 if n == 0 else 6) if close else 0
            ax.annotate(draft, point, xytext=(6, shift), textcoords="offset points", color=ink, fontsize=8, va="center")
    ax = axes[2]
    longest = max((r["k"] for r in one if r.get("per_position")), default=None)
    for draft, colour in colours.items():
        r = next((r for r in one if r["draft"] == draft and r["k"] == longest and r.get("per_position")), None)
        if r:
            ax.plot(range(1, len(r["per_position"]) + 1), r["per_position"], color=colour, lw=2, label=draft)
    ax.set_title(
        f"Share accepted at each position, {longest} drafted"
        if longest
        else "Share accepted at each position: not measured",
        loc="left",
        fontsize=10,
        color=ink,
    )
    ax.set_xlabel("position in the draft", color=quiet, fontsize=8)
    ax.set_ylim(0, 1)
    for ax in axes:
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=quiet, labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    main()
