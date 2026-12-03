#!/bin/bash
# 3 Dec: KumoTabular fine-tuned on the calibration scans against the same model in context alone (CURATION E80;
# runs/htr/curate/prototypes/quality_finetune.py, NVIDIA's own fine-tuning recipe), on a quiet GPU 2: five folds of
# whole volumes for "bad", at two learning rates. It runs in the pool read's own session BEFORE the read is
# started again (the session's command line starts the read after it), so the reader's server is not started twice:
#   tmux new -d -s poolread "bash runs/htr/kumo_finetune_gpu.sh; SERVE=... bash runs/htr/pool_rest_read.sh ..."
# It waits for Jev's speed check (tmux quant) to end and the card to be free, at most 20 minutes, and gives the card
# back after at most 20 minutes whatever happens. Environment: LRS, STEPS, EVERY, BUDGET (seconds a learning rate), OUT.
# Queued a second time by after_pool.sh (3 Dec): 200 steps at 1e-6 and 3e-6, since at 1e-6 every fold was still
# improving at step 40. Log: runs/htr/kumo_finetune.log; results in OUT.
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/kumo_finetune.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
OUT=${OUT:-/mnt/scratch/gabriel/htr/quality/finetune_2026-12-03}
for _ in $(seq 240); do
  tmux has-session -t =quant 2>/dev/null || { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2)" -lt 2000 ] && break; }
  sleep 5
done
tmux has-session -t =quant 2>/dev/null && { log "Jev's speed check still runs after 20 minutes: not fine-tuning now"; exit 0; }
log "KumoTabular's fine-tune against its in-context use, five folds; card $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i 2)"
# "bad" at two learning rates (the guide: between 1e-6 and 1e-5), a step's query drawn by volume
for lr in ${LRS:-1e-5 1e-6}; do
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0 timeout $(( ${BUDGET:-420} + 240 )) /mnt/scratch/gabriel/envs/sdm/bin/python \
    runs/htr/curate/prototypes/quality_finetune.py "$OUT/lr$lr" --target bad --lr $lr --steps ${STEPS:-40} --every ${EVERY:-4} --budget ${BUDGET:-420} >> $LOG 2>&1
  log "bad at $lr ended with $?"
done
log "finished (Kumo's fine-tune comparison); card $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
