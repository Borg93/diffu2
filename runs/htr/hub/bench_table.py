"""One line for each `vllm bench serve` result of a folder (bench_serve.sh): throughput, the time before the first
token and the time per output token, and how much of a page's time the first-token wait is.

    python runs/htr/hub/bench_table.py [/mnt/scratch/gabriel/htr/bench_serve] [name ...]
"""

import json
import re
import statistics
import sys
from pathlib import Path

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/scratch/gabriel/htr/bench_serve")
names = sys.argv[2:]
rows = []
for path in folder.glob("*_draft*_c*.json"):
    name, draft, flight = re.fullmatch(r"(.+)_draft(\d+)_c(\d+)", path.stem).groups()
    if names and name not in names:
        continue
    rows.append((int(draft), int(flight), name, json.loads(path.read_text())))
print(f"{'arm':<14}{'draft':>5}{'flight':>7}{'pages/s':>9}{'tok/s':>7}{'TTFT ms':>9}{'TPOT ms':>9}{'page ms':>9}{'p90 ms':>8}{'TTFT share':>11}{'tokens':>8}{'capped':>7}")
for draft, flight, name, r in sorted(rows, key=lambda row: (row[0], row[1], row[2])):
    share = sum(r["ttfts"]) / sum(r["latencies"])
    capped = sum(n >= 4000 for n in r["output_lens"])
    print(f"{name:<14}{draft:>5}{flight:>7}{r['request_throughput']:>9.2f}{r['output_throughput']:>7.0f}{r['median_ttft_ms']:>9.0f}{r['median_tpot_ms']:>9.2f}"
          f"{r['median_e2el_ms']:>9.0f}{r['p90_e2el_ms']:>8.0f}{share:>10.0%} {statistics.median(r['output_lens']):>7.0f}{capped:>7}")
