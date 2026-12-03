#!/bin/bash
# After a reboot of dmlpai01: GPU 2's guards and queue started again, each in its tmux session, none twice. (First
# written 27 Nov, when GPU 2's driver wedged and the machine was rebooted; rewritten 3 Dec for the present queue.)
#   bash runs/htr/after_reboot.sh        Log: runs/htr/after_reboot.log
# The guards: gpu_watchdog.sh (the driver answers; no browser on an NVIDIA GPU), gpu_keeper.sh (GPU 2 not idle).
# The queue: the pool read while pool_v5 is not read to its end, then after_pool.sh (RL's control, the two
# fine-tunes, pool_v2 read again), which goes on where it was. GPU 2 only: GPUs 0 and 1 are other people's.
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/htr/after_reboot.log; }
timeout 30 nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> runs/htr/after_reboot.log 2>&1 || { log "nvidia-smi does not answer: nothing started"; exit 1; }
# the watchdog's mark of a wedged driver stops the keeper; the driver has just answered, so the mark is put aside
[ -e runs/htr/GPU_WEDGED ] && { mv runs/htr/GPU_WEDGED "runs/htr/GPU_WEDGED.$(date +%m%d-%H%M)"; log "the wedge mark of before the reboot is put aside (runs/htr/GPU_WEDGED.*)"; }
start() { tmux has-session -t "=$1" 2>/dev/null && log "$1: runs already" || { tmux new-session -d -s "$1" "$2"; log "$1: started"; }; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr  # the reader's server lives in a window of htr
start watchdog "bash runs/htr/gpu_watchdog.sh"
start keeper "bash runs/htr/gpu_keeper.sh"
if grep -q "pool_v5 read:" runs/htr/pool_rest_read.log 2>/dev/null; then log "pool_v5 is read to its end: no pool read"
else start poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; fi
start rlwait "bash runs/htr/after_pool.sh"
