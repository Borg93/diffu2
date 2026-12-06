#!/bin/bash
# 6 Dec: GPU 2's queue started again after the night of 5 Dec, when the soak run stopped itself (its guard took its
# own container for another user's process) and the full-size RL run ended in its mining (all 8,192 candidate pages
# in memory at once: Ray ended the worker at 480 GB). Both repaired (sglang_soak.sh's ours(), htr_evaluate.py's
# chunks). First each repair on a short trial, then the queue as it was: pool_v2_reread.sh, which runs
# before_filler.sh (the soak run on GPU 2 and GPU 1, the full-size RL run, Jev) and then the filler.
#   tmux new -d -s gpu2 "bash runs/htr/recover_6dec.sh"      Log: runs/htr/recover_6dec.log
# The session is named gpu2 so that gpu_keeper.sh leaves the card to it.
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/recover_6dec.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
R=/mnt/scratch/gabriel/htr/rlvr/runs
P=smoke_$(date +%m%d_%H%M)
log "trial 1: the RL recipe's smallest run with the evaluation in chunks of 6 pages ($P)"
if HTR_EVAL_CHUNK=6 PROFILE=tiny bash runs/htr/rlvr/run_rlvr.sh $P > /dev/null 2>&1; then
  log "trial 1 passed: $(grep -a -c 'evaluated [0-9]* of' $R/$P.log) chunks evaluated; $(grep -a -o 'RL pages: {.\{0,160\}' $R/$P.log | head -n 1)"
else
  log "trial 1 FAILED: $(sed -E 's/\x1b\[[0-9;]*m//g' $R/$P.log | grep -a -v 'it/s\]' | tail -n 5 | cut -c1-300 | tr '\n' ';')"
fi
log "trial 2: the soak run's script on 4 pages"
PAGES=4 NAME=trial_$(date +%m%d_%H%M) MARK=/mnt/scratch/gabriel/moss_bench/soak500/TRIAL_DONE_$(date +%m%d_%H%M) bash runs/htr/sglang_soak.sh > /dev/null 2>&1
log "trial 2 ended with $?: $(tail -n 12 runs/htr/sglang_soak.log | grep -a 'rows:\|FAILED\|stopping\|not started' | cut -c1-200 | tr '\n' ';')"
log "the queue: pool_v2_reread.sh (before_filler.sh: the soak run, the full-size RL run, Jev; then the filler)"
bash runs/htr/pool_v2_reread.sh
log "finished"
