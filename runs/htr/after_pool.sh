#!/bin/bash
# 3 Dec: what GPU 2 does once the pool read has read pool_v5 to its end (expected Fri 4 Dec, evening). In tmux gpu2,
# one after the other, each started only when the one before has ended:
#   1. RL's control (rl_control.sh, CURATION E72): about 6 hours; beside it, on the CPU (tmux columns), the reader's
#      columns of pool_v5 joined (curate/columns_refresh.sh pool_v5)
#   2a. KumoTabular's fine-tune once more, longer (kumo_finetune_gpu.sh, E80: 200 steps at two learning rates, at most
#      an hour); the scoring below uses the pretrained model whatever it says (a win is acted on by hand)
#   2. every pool scan with a reading scored again by Kumo with the reader's columns (kumo_score_v2.sh, E68): about
#      20 minutes, stopped after 90 at the latest
#   3. the two fine-tunes (after_rl_control.sh, backlog GPU items 8 and 7): E60's old-label arm again from its
#      pretraining's last checkpoint, then NVIDIA's fine-tune recipe; about 19.5 hours each
#   4. the trusted pages and pool_v2 read again by the present reader (pool_v2_reread.sh): a filler, about 42 hours
# This waits in a session of another name (rlwait) on purpose: gpu_keeper.sh leaves GPU 2 alone while a session
# named gpu2 lives, so a job that only waits must not carry that name, or a pool read that died would never be
# started again and the wait would never end.
# After a reboot or a stop, start it again (after_reboot.sh does): each part goes on where it was. RL's control
# resumes its own run (rl_control_data/STATE) or is skipped when done (DONE); Kumo's scoring skips the scans it has
# (or all of it: its folder's DONE); a fine-tune resumes from its newest checkpoint or is skipped (its run folder's
# TRAINED, CHAIN_DONE); the reading skips the pages it has.
#   tmux new -d -s rlwait "bash runs/htr/after_pool.sh"        Log: runs/htr/after_pool.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" >> runs/htr/after_pool.log; }
# Read to its end: the pool read's own closing line, and as many readings as the set has rows (pool_v3 and pool_v4
# ended so: 1,085,338 and 1,085,241 of as many). The line alone is also written when the server died under the read.
READ=runs/htr/curate/pool_read/pool_v5_vllm.jsonl; ROWS=$(wc -l < /mnt/scratch/gabriel/htr/pool_v5_nemotron/pages.jsonl)
log "waiting for the pool read to end: 'pool_v5 read:' in runs/htr/pool_rest_read.log and $ROWS readings (now $(wc -l < $READ))"
n=0
until grep -q "pool_v5 read:" runs/htr/pool_rest_read.log 2>/dev/null && [ "$(wc -l < $READ)" -ge "$ROWS" ]; do
  sleep 60; n=$((n + 1))
  if [ $((n % 30)) = 0 ] && grep -q "pool_v5 read:" runs/htr/pool_rest_read.log 2>/dev/null; then
    log "the pool read wrote its closing line with $(wc -l < $READ) of $ROWS readings: not at its end (gpu_keeper.sh starts it again when GPU 2 is idle)"
  fi
done
while tmux has-session -t =gpu2 2>/dev/null; do log "a session gpu2 is alive: waiting for it to end"; sleep 300; done
log "the pool read ended: $(grep 'pool_v5 read:' runs/htr/pool_rest_read.log | tail -n 1); starting the queue in tmux gpu2"
# the reader's columns of pool_v5, joined on the CPU while RL's control trains (Kumo's scoring, below, reads them)
tmux has-session -t =columns 2>/dev/null || tmux new-session -d -s columns "bash runs/htr/curate/columns_refresh.sh pool_v5"
tmux new-session -d -s gpu2 "NOWAIT=1 RESTART=0 bash runs/htr/rl_control.sh; LRS='1e-6 3e-6' STEPS=200 EVERY=10 BUDGET=1500 OUT=/mnt/scratch/gabriel/htr/quality/finetune_long bash runs/htr/kumo_finetune_gpu.sh; bash runs/htr/kumo_score_v2.sh; NOWAIT=1 RESTART=0 bash runs/htr/after_rl_control.sh; bash runs/htr/pool_v2_reread.sh"
