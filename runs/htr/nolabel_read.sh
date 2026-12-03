#!/bin/bash
# 3 Dec: the 25,123 page sides the old pipeline put no line on though they hold writing (CURATION E70, built 24 Nov:
# /mnt/scratch/gabriel/htr/nolabel_v1), read by the pool read's reader through the pool read's own running server
# (port 8012, shared with it: nothing is paused; the two clients share the server's pages a second). Waits for the
# guide check's GPU half to give the server back. Resumable: pages already in the output are skipped; a page whose
# request failed (the server stopped for another test) is taken by the next run.
#   tmux new -d -s nolabel "bash runs/htr/nolabel_read.sh"        Log: runs/htr/nolabel_read.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/nolabel_read.log; log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
SET=/mnt/scratch/gabriel/htr/nolabel_v1/pages; O=runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl; URL=http://127.0.0.1:8012/v1
[ "${NOWAIT:-0}" = 1 ] || until grep -q "pool read started again" runs/htr/guide_check.log 2>/dev/null; do sleep 30; done
for _ in $(seq 120); do curl -sf $URL/models > /dev/null && break; sleep 15; done
curl -sf $URL/models > /dev/null || { log "no server at $URL"; exit 1; }
log "reading $(wc -l < $SET.jsonl) pages through $URL ($(curl -s $URL/models | python3 -c "import sys,json;print(json.load(sys.stdin)['data'][0].get('root'))" 2>/dev/null)); read before: $(cat $O 2>/dev/null | wc -l)"
for try in 1 2 3; do
  SET=$SET URLS=$URL OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/verify/parse_vllm_pool_read.py $O ${CLIENTS:-64} 2>&1 | tee -a ${O%.jsonl}.log | tail -n 1 | tee -a $LOG
done
log "read: $(wc -l < $O) of $(wc -l < $SET.jsonl) pages; $(python3 - "$O" <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8").read().split("\n") if l]
ends = {}
for r in rows: ends[r["finish"]] = ends.get(r["finish"], 0) + 1
chars = sorted(len(r["prediction"]) for r in rows)
print(f"ended: {ends}; characters read a page: median {chars[len(chars) // 2]}, a tenth under {chars[len(chars) // 10]}, a tenth over {chars[9 * len(chars) // 10]}; empty: {sum(c == 0 for c in chars)}")
PY
)"
log "finished (nolabel read)"
