#!/bin/bash
# CURATION E99 (11 Dec, Gabriel: "If you need to use gpu2 aswell you can pause it and do test there in parallel"):
# GPU 2's training is frozen where it stands (SIGSTOP to its process group: nothing is killed, its memory stays on
# the card, no checkpoint or resume is involved), the queues named run on GPU 2 with their own port and server
# window, and the training is continued (SIGCONT) when they end, however they end.
#   tmux new-window -d -t htr -n gpu2q "bash runs/htr/hub/gpu2_parallel.sh PGID after_soak4 after_soak5 after_soak6"
# PGID: the trainer's process group (ps -o pgid= -p <trainer pid>). Log: /mnt/scratch/gabriel/htr/gpu2_parallel.log
cd /home/gabriel/Desktop/diffu2 || exit 1
PG=${1:?the process group of the trainer}; shift; S=/mnt/scratch/gabriel/htr
log() { echo "[$(date '+%F %T')] $*" | tee -a $S/gpu2_parallel.log; }
[ "$(ps -o pgid= -p "$PG" 2>/dev/null | tr -d ' ')" = "$PG" ] || { log "no process group $PG: nothing paused, nothing run"; exit 1; }
resume() { kill -CONT -- -"$PG" 2>/dev/null && log "training continued (process group $PG)"; }
trap resume EXIT
kill -STOP -- -"$PG" || exit 1
log "training paused (process group $PG): $*"
for _ in $(seq 60); do [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 2)" -le 1 ] && break; sleep 2; done
# WIN: tmux takes a window name as a prefix when no window has exactly that name, so the other queue's
# `kill-window -t htr:speedsrv` closed a window named speedsrv2 (20:45); this name shares no prefix with it
export GPU=2 PORT=8015 WIN=two_srv IGNORE_PID=$PG FRACTION=0.5
for queue in "$@"; do
  mkdir -p $S/$queue; log "$queue starts"
  bash runs/htr/hub/$queue.sh > $S/$queue/queue.log 2>&1; log "$queue ended with exit $?"
done
