#!/bin/bash
# 9 Dec: every scan without a VL caption described (Gabriel 6 Dec: "We want the vl captions"; CURATION backlog 9):
# 3,054,223 scans in a seeded random order (vl/rest_scans.jsonl), by Nemotron 3.5 Super VL on GPU 2, the same form as
# the 130,666 described before (diffu-curate columns vl-describe). About 2.9 scans a second by the earlier runs: about
# 12 days. Resumable (rows already in vl/rest.jsonl are skipped): stop with `docker stop nemotron-vl`, start again the
# same way. The join into scans.lance waits for the run's end (or a stop).
#   tmux new -d -s gpu2 "bash runs/htr/curate/vl_describe_rest.sh"      Log: runs/htr/curate/vl/rest.log
# A second server on another card (9 Dec: GPU 1 lent until 08:00) takes the list from its end into its own file, so
# the two never write one file and meet only at the list's middle; the join takes both files:
#   GPU=1 PORT=8021 NAME=nemotron-vl-g1 TAG=g1 REVERSE=1 bash runs/htr/curate/vl_describe_rest.sh
cd /home/gabriel/Desktop/diffu2 || exit 1
GPU=${GPU:-2}; PORT=${PORT:-8011}; NAME=${NAME:-nemotron-vl}; TAG=${TAG:+_$TAG}
V=runs/htr/curate/vl; LIST=$V/rest_scans.jsonl; OUT=$V/rest$TAG.jsonl
if [ "${REVERSE:-0}" = 1 ]; then tac $V/rest_scans.jsonl > $V/rest_scans_reversed.jsonl; LIST=$V/rest_scans_reversed.jsonl; fi
log() { echo "[$(date '+%F %T')] $*" | tee -a $V/rest$TAG.log; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux kill-window -t htr:vl$TAG 2>/dev/null; sleep 3
tmux new-window -d -t htr -n vl$TAG "bash runs/htr/curate/serve_vl.sh $GPU $PORT $NAME"
sleep 30
until curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; do sleep 15; docker ps --format '{{.Names}}' | grep -q -x $NAME || { log "FAILED: the VL server did not start ($V/serve_$NAME.log)"; exit 1; }; done
log "server up on GPU $GPU: describing $(wc -l < $LIST) scans, $(cat $OUT 2>/dev/null | wc -l) done before"
for try in 1 2 3; do
  NUMPY_MADVISE_HUGEPAGE=0 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run diffu-curate columns vl-describe $LIST $OUT $PORT 2>&1 | tee -a $V/rest$TAG.log | tail -n 1
  docker ps --format '{{.Names}}' | grep -q -x $NAME || { log "server gone: stopped at $(wc -l < $OUT)"; exit 0; }
done
log "done: $(wc -l < $OUT) described"
docker stop $NAME
