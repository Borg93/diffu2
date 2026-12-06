#!/bin/bash
# Toponymy's clusterers over the described scans (CURATION E87), on the CPU: waits for the soak run to end (a timed
# benchmark), then runs toponymy_clusters.py on all of them with 32 threads.
#   tmux new -d -s toponymy "bash runs/htr/toponymy_clusters.sh"      Log: runs/htr/toponymy_clusters.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/toponymy_clusters.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
ended() { grep -c "finished (the soak run)" runs/htr/sglang_soak.log; }
before=$(ended); log "waiting for the soak run to end"
while [ "$(ended)" -le "$before" ]; do sleep 30; done
log "started"
NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=32 NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system nice -n 10 \
  /mnt/scratch/gabriel/envs/toponymy/venv/bin/python runs/htr/curate/prototypes/toponymy_clusters.py \
  /mnt/scratch/gabriel/htr/toponymy_1206/all >> $LOG 2>&1
log "ended with $?"
