"""GPU kernels of a torch profiler trace of the served reader (CURATION E99; the method of the PyTorch profile-model
skill: kernel events, their share of the time, gaps). For each trace: the share of the span with a kernel running,
the kernel time, how many kernels are tiny, memory copies, the gaps, and the top kernels with their shares.

    python3 runs/htr/hub/trace_kernels.py /path/to/prof_NAME/rank0.*.pt.trace.json.gz ...
    TOP=25 ... lists more kernels (default 9).

Traces come from runs/htr/hub/profile_serve.sh (vLLM's --profiler-config torch, /start_profile and /stop_profile).
"""
import os
import gzip, json, sys, collections
for path in sys.argv[1:]:
    ev = json.load(gzip.open(path))["traceEvents"]
    k = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X"]
    mem = [e for e in ev if e.get("cat") in ("gpu_memcpy", "gpu_memset") and e.get("ph") == "X"]
    k.sort(key=lambda e: e["ts"]); t0, t1 = k[0]["ts"], max(e["ts"] + e["dur"] for e in k)
    busy = 0; end = t0
    for e in k:  # union of kernel intervals: time with at least one kernel running
        s, f = e["ts"], e["ts"] + e["dur"]
        if f > end: busy += f - max(s, end); end = f
    gaps = sorted((b["ts"] - (a["ts"] + a["dur"]) for a, b in zip(k, k[1:])), reverse=True)
    tot = sum(e["dur"] for e in k); by = collections.defaultdict(lambda: [0, 0])
    for e in k: by[e["name"][:70]][0] += e["dur"]; by[e["name"][:70]][1] += 1
    small = sum(1 for e in k if e["dur"] < 10)
    print(f"== {path.split('/')[-2]}: {len(k)} kernels over {(t1 - t0) / 1e6:.2f} s, a kernel running {100 * busy / (t1 - t0):.1f} % of it; kernel time {tot / 1e6:.2f} s; "
          f"kernels under 10 us: {100 * small / len(k):.0f} % of calls; memcpy/memset {sum(e['dur'] for e in mem) / 1e6:.3f} s; largest gaps {[round(g / 1e3) for g in gaps[:5]]} ms; gaps over 1 ms: {sum(g for g in gaps if g > 1000) / 1e6:.2f} s")
    for name, (d, n) in sorted(by.items(), key=lambda x: -x[1][0])[: int(os.environ.get('TOP', 9))]:
        print(f"   {100 * d / tot:5.1f} %  {d / 1e6:6.3f} s  {n:6d} calls  {d / n:8.0f} us  {name}")
