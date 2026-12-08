#!/bin/bash
# 8 Dec: pool_v2's second read goes on where it stopped (stopped by hand for the speed run, runs/htr/hub/speed_all.sh),
# without pool_v2_reread.sh's first step (before_filler.sh, whose jobs are done). Resumable like it.
#   tmux new -d -s gpu2 "bash runs/htr/pool_v2_resume.sh"      Log: runs/htr/pool_v2_reread.log
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=runs/htr/curate/pool_read; URL=http://127.0.0.1:8012; set=pool_v2
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/htr/pool_v2_reread.log; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux kill-window -t htr:parse2 2>/dev/null && sleep 30
tmux new-window -d -t htr -n parse2 "GPU=2 PORT=8012 FRACTION=0.85 SEQS=128 DRAFT=16 bash runs/htr/parse_serve.sh $S/serve/parse-selftrain2-draftv1 2>&1 | tee runs/htr/verify/parse_serve_selftrain2.log"
until curl -s -m 2 $URL/v1/models > /dev/null 2>&1; do sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x parse2 || { log "FAILED server"; exit 1; }; done
log "server up: reading $set again, resumed ($(wc -l < $O/${set}_selftrain2_vllm.jsonl) of $(wc -l < $S/${set}_nemotron/pages.jsonl) read before)"
for try in 1 2 3; do
  SET=$S/${set}_nemotron/pages URLS=$URL/v1 OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/verify/parse_vllm_pool_read.py $O/${set}_selftrain2_vllm.jsonl 128 2>&1 | tee -a $O/${set}_selftrain2_vllm.log | tail -n 1
  tmux list-windows -t htr -F '#W' | grep -q -x parse2 || { log "server gone: stopped"; exit 0; }
done
log "$set read again: $(wc -l < $O/${set}_selftrain2_vllm.jsonl)"
tmux kill-window -t htr:parse2
log "finished (pool_v2 read again)"
