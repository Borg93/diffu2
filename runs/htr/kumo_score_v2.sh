#!/bin/bash
# 3 Dec: every pool scan that has a reading scored again by KumoTabular, now with the reader's columns (CURATION
# E68, F6: AUC 0.904 -> 0.934 on the calibration scans). On GPU 2 between RL's control and the two fine-tunes
# (after_pool.sh), alone on the card: the first scoring ran at 2,650 scans a second there, so about 20 minutes.
# Not beside the pool read: its server leaves 6.7 GB of the card and this takes 7 (probe of 3 Dec, 63,340 scans beside
# the pool read: 1,534 a second, 7.1 GiB held).
# It scores what scans.lance holds: after_pool.sh starts columns_refresh.sh pool_v5 on the CPU when the pool read
# ends, and this waits for it (tmux columns) for up to WAIT_S seconds. ONLY_READ=1: a scan without a reading yet is
# left for a later run into the same folder, so nothing is scored too early. Read-only on scans.lance; the scores are
# parquet parts in OUT, joined as columns by hand afterwards (quality_bad, quality_cer; tag the table first).
# Run again at any time: a scan a part holds is skipped; OUT/DONE says a run reached its end (remove it to score the
# scans read since).
#   bash runs/htr/kumo_score_v2.sh          Log: runs/htr/kumo_score_v2.log
# Fine-tuned weights (E80): a target whose weights WEIGHTS holds (kumo_finetune_gpu.sh with DECIDE=1 writes them only
# when fine-tuning won beyond noise) is scored with them, the other with the pretrained model; the log says which.
# Environment: OUT, WAIT_S (7200), LIMIT_S (5400: the scoring is stopped after that long, and goes on next time),
# WEIGHTS (/mnt/scratch/gabriel/htr/quality/finetune_long/final), GPU (2).
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/kumo_score_v2.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
OUT=${OUT:-/mnt/scratch/gabriel/htr/quality/scores_v2}; mkdir -p "$OUT"; GPU=${GPU:-2}
WEIGHTS=${WEIGHTS:-/mnt/scratch/gabriel/htr/quality/finetune_long/final}; ls "$WEIGHTS"/kumo_*.pt > /dev/null 2>&1 || WEIGHTS=
[ -f "$OUT/DONE" ] && { log "$OUT/DONE is there: nothing to do"; exit 0; }
for _ in $(seq $(( ${WAIT_S:-7200} / 30 ))); do tmux has-session -t =columns 2>/dev/null || break; sleep 30; done
tmux has-session -t =columns 2>/dev/null && log "the columns refresh still runs: scoring the scans that have a reading in scans.lance now, the rest next time"
log "scoring into $OUT ($(ls "$OUT"/part-*.parquet 2>/dev/null | wc -l) parts there); weights: ${WEIGHTS:-pretrained}; GPU $GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU)"
ONLY_READ=1 WEIGHTS=$WEIGHTS CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system nice -n 10 \
  timeout "${LIMIT_S:-5400}" /mnt/scratch/gabriel/envs/sdm/bin/python runs/htr/curate/prototypes/quality_score_v2.py "$OUT" >> $LOG 2>&1
status=$?
[ $status = 0 ] && ! tmux has-session -t =columns 2>/dev/null && date '+%F %T' > "$OUT/DONE"
log "ended with $status: $(ls "$OUT"/part-*.parquet 2>/dev/null | wc -l) parts in $OUT; $(tail -n 2 $LOG | head -n 1 | cut -c1-160)"
