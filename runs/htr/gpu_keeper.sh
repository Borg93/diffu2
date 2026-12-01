#!/bin/bash
# 1 Dec: GPU 2 is never left idle. The pool read (runs/htr/pool_rest_read.sh, pools v3 to v5 through the reader on
# GPU 2, resumable) is the standing job; the generator and reader tests pause it and start it again when they end. A
# test that dies before that, or a reboot, left the GPU idle (27-30 Nov: three days). Every 5 minutes: if GPU 2 holds
# under 2 GB and no session of ours that uses it is alive (poolread, quant*, gpu2, score), twice in a row, the pool
# read is started again. It does nothing while the driver does not answer or runs/htr/GPU_WEDGED is there
# (gpu_watchdog.sh), and it stops for good once a pool read it started ends without a page more (all pools read).
# Run: tmux new -d -s keeper "bash runs/htr/gpu_keeper.sh". Log: runs/htr/gpu_keeper.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" >> runs/htr/gpu_keeper.log; }
pages() { cat runs/htr/curate/pool_read/pool_v[345]_vllm.jsonl 2>/dev/null | wc -l; }
log "keeping GPU 2 busy"; idle=0; started_at=
while sleep 300; do
  [ -e runs/htr/GPU_WEDGED ] && continue
  used=$(timeout 20 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 2>/dev/null) || continue
  if [ "${used:-99999}" -lt 2000 ] && ! tmux ls -F '#S' 2>/dev/null | grep -q -x -E 'poolread|quant[0-9]*|gpu2|score'; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -lt 2 ] && continue
  now=$(pages)
  if [ -n "$started_at" ] && [ "$now" = "$started_at" ]; then log "the pool read ended without a page more ($now read): every pool is read, nothing is queued for GPU 2"; exit 0; fi
  tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr  # pool_rest_read.sh opens its server in a window of htr
  tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "GPU 2 idle for 10 minutes ($used MiB, no session of ours): the pool read started again at $now pages"; started_at=$now; idle=0
done
