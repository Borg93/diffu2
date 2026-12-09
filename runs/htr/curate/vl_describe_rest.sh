#!/bin/bash
# 9 Dec: every scan without a VL caption described (Gabriel 6 Dec: "We want the vl captions"; CURATION backlog 9):
# 3,054,223 scans in a seeded random order (vl/rest_scans.jsonl), by Nemotron 3.5 Super VL on GPU 2, the same form as
# the 130,666 described before (diffu-curate columns vl-describe). About 2.9 scans a second by the earlier runs: about
# 12 days. Resumable (rows already in vl/rest.jsonl are skipped): stop with `docker stop nemotron-vl`, start again the
# same way. The join into scans.lance waits for the run's end (or a stop).
#   tmux new -d -s gpu2 "bash runs/htr/curate/vl_describe_rest.sh"      Log: runs/htr/curate/vl/rest.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/htr/curate/vl/rest.log; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux kill-window -t htr:vl 2>/dev/null; sleep 3
tmux new-window -d -t htr -n vl "bash runs/htr/curate/serve_vl.sh 2 8011"
until curl -s -m 2 http://127.0.0.1:8011/v1/models > /dev/null 2>&1; do sleep 15; docker ps --format '{{.Names}}' | grep -q -x nemotron-vl || { log "FAILED: the VL server did not start (runs/htr/curate/vl/serve.log)"; exit 1; }; done
log "server up: describing $(wc -l < runs/htr/curate/vl/rest_scans.jsonl) scans, $(cat runs/htr/curate/vl/rest.jsonl 2>/dev/null | wc -l) done before"
for try in 1 2 3; do
  NUMPY_MADVISE_HUGEPAGE=0 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run diffu-curate columns vl-describe runs/htr/curate/vl/rest_scans.jsonl runs/htr/curate/vl/rest.jsonl 8011 2>&1 | tee -a runs/htr/curate/vl/rest.log | tail -n 1
  docker ps --format '{{.Names}}' | grep -q -x nemotron-vl || { log "server gone: stopped at $(wc -l < runs/htr/curate/vl/rest.jsonl)"; exit 0; }
done
log "done: $(wc -l < runs/htr/curate/vl/rest.jsonl) described"
docker stop nemotron-vl
