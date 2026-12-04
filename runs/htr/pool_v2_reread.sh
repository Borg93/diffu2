#!/bin/bash
# 3 Dec: the trusted pages (139,937) and pool_v2 (969,945) read again by the reader that read pools v3 to v5
# (nemotron-parse-selftrain-finetune2 checkpoint-3000, test CER 6.63 %). They were read by nemotron-parse-more (7.55 %),
# so their read_disagreement is a weaker reader's: median 0.096 against 0.093 for pool_v3 and pool_v4 (which agree
# with each other to three digits), 20.9 % of pages under 0.05 against 22.0 %. Small, and it moves about one page in a
# hundred across a cut at 0.05. The last job of GPU 2's queue (after_pool.sh), a filler: about 42 hours at 7.3 pages a
# second, resumable, stopped at any time without loss (tmux kill-window -t htr:parse2 stops its server; the reading
# script then ends by itself). The readings go to files of their own, pool_read/SET_selftrain2_vllm.jsonl: the first
# readings and the table's columns stay as they are until these are joined.
#   bash runs/htr/pool_v2_reread.sh        (in tmux gpu2, by after_pool.sh)        Log: runs/htr/pool_v2_reread.log
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=runs/htr/curate/pool_read; URL=http://127.0.0.1:8012
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/htr/pool_v2_reread.log; }
bash runs/htr/before_filler.sh  # 4 Dec: the full-size RL run and Jev over the band come before this filler
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux kill-window -t htr:parse2 2>/dev/null && sleep 30
tmux new-window -d -t htr -n parse2 "GPU=2 PORT=8012 FRACTION=0.85 SEQS=128 DRAFT=16 bash runs/htr/parse_serve.sh $S/serve/parse-selftrain2-draftv1 2>&1 | tee runs/htr/verify/parse_serve_selftrain2.log"
until curl -s -m 2 $URL/v1/models > /dev/null 2>&1; do sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x parse2 || { log "FAILED server"; exit 1; }; done
for set in trusted_v1 pool_v2; do
  log "server up: reading $set again ($(cat $O/${set}_selftrain2_vllm.jsonl 2>/dev/null | wc -l) of $(wc -l < $S/${set}_nemotron/pages.jsonl) read before)"
  for try in 1 2 3; do
    SET=$S/${set}_nemotron/pages URLS=$URL/v1 OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/verify/parse_vllm_pool_read.py $O/${set}_selftrain2_vllm.jsonl 128 2>&1 | tee -a $O/${set}_selftrain2_vllm.log | tail -n 1
  done
  log "$set read again: $(wc -l < $O/${set}_selftrain2_vllm.jsonl)"
done
tmux kill-window -t htr:parse2
log "finished (pool_v2 and trusted read again)"
