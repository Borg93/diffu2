#!/bin/bash
# 3 Dec: KumoTabular fine-tuned on the calibration scans against the same model in context alone (CURATION E80;
# runs/htr/curate/prototypes/quality_finetune.py, NVIDIA's own fine-tuning recipe): five folds of whole volumes, a
# step's query drawn by volume, each target at each learning rate (the guide: between 1e-6 and 1e-5).
#
# First run (3 Dec 13:50, GPU 2, 40 steps, "bad" at 1e-5 and 1e-6): +0.002 AUC, inside the noise, every fold still
# improving at step 40 at 1e-6. Hence the long run: 200 steps, both targets.
#
# DECIDE=1: when the folds are compared, a target is fine-tuned once on all the scans (--final, weights in OUT/final)
# if fine-tuning won beyond noise at some learning rate: the 95 % interval of the gain (AUC for "bad", Spearman for
# "cer_matched"; volumes drawn again) lies above 0 and, for "bad", average precision did not fall. The largest such
# gain's learning rate is used. kumo_score_v2.sh scores the pools with the weights it finds in OUT/final, and with
# the pretrained model for a target that has none. OUT/DECISION says what was decided, OUT/DONE that the run reached
# its end: a later call with the same OUT (after_pool.sh's) then does nothing.
#
# It waits (20 minutes at most) for the card to be free and for tmux `quant` (a check on GPU 2) to end.
#   GPU=1 TARGETS='bad cer_matched' LRS='1e-6 3e-6' STEPS=200 EVERY=10 BUDGET=2400 DECIDE=1 \
#     OUT=/mnt/scratch/gabriel/htr/quality/finetune_long bash runs/htr/kumo_finetune_gpu.sh
# Environment: GPU (2), TARGETS (bad), LRS (1e-5 1e-6), STEPS (40), EVERY (4), BUDGET (420: seconds a target and
# learning rate), DECIDE (0), OUT. Log: runs/htr/kumo_finetune.log; results in OUT/TARGET_lrLR.
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/kumo_finetune.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
OUT=${OUT:-/mnt/scratch/gabriel/htr/quality/finetune_2026-12-03}; GPU=${GPU:-2}
STEPS=${STEPS:-40}; EVERY=${EVERY:-4}; BUDGET=${BUDGET:-420}
PY=/mnt/scratch/gabriel/envs/sdm/bin/python
[ -e "$OUT/DONE" ] && { log "$OUT/DONE is there ($(cat "$OUT/DONE")): nothing to do"; exit 0; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
for _ in $(seq 240); do
  { [ "$GPU" != 2 ] || ! tmux has-session -t =quant 2>/dev/null; } && [ "$(used)" -lt 2000 ] && break
  sleep 5
done
[ "$(used)" -lt 2000 ] || { log "GPU $GPU is not free after 20 minutes ($(used) MiB): not fine-tuning now"; exit 0; }
log "KumoTabular's fine-tune against its in-context use on GPU $GPU, five folds: targets ${TARGETS:-bad}, learning rates ${LRS:-1e-5 1e-6}, $STEPS steps; results in $OUT"
tune() {  # tune FOLDER ARGUMENT ...: quality_finetune.py on the card, its words in the log
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0 timeout $(( BUDGET + 600 )) $PY \
    runs/htr/curate/prototypes/quality_finetune.py "$@" --steps "$STEPS" --every "$EVERY" >> $LOG 2>&1
}
for target in ${TARGETS:-bad}; do
  for lr in ${LRS:-1e-5 1e-6}; do
    tune "$OUT/${target}_lr$lr" --target "$target" --lr "$lr" --budget "$BUDGET"
    log "$target at $lr ended with $?"
  done
done
if [ "${DECIDE:-0}" = 1 ]; then
  mkdir -p "$OUT/final"
  for target in ${TARGETS:-bad}; do
    lr=$(python3 - "$OUT" "$target" <<'PY'
import glob
import json
import sys

out, target = sys.argv[1:3]
main = "AUC" if target == "bad" else "Spearman"
won = []
for path in glob.glob(f"{out}/{target}_lr*/{target}_summary.json"):
    summary = json.loads(open(path, encoding="utf-8").read())
    if summary[main]["low"] > 0 and summary.get("AP", {"gain": 0.0})["gain"] >= 0:
        won.append((summary[main]["gain"], summary["lr"]))
print(f"{max(won)[1]:g}" if won else "")
PY
)
    if [ -n "$lr" ]; then
      log "$target: fine-tuning won beyond noise at $lr: fine-tuning once on all the scans"
      tune "$OUT/final" --target "$target" --lr "$lr" --final
      [ -s "$OUT/final/kumo_$target.pt" ] && echo "$target: fine-tuned at $lr ($OUT/final/kumo_$target.pt)" >> "$OUT/DECISION" || { log "$target: the final fine-tune left no weights"; echo "$target: pretrained (the final fine-tune failed)" >> "$OUT/DECISION"; }
    else
      log "$target: fine-tuning did not win beyond noise at any learning rate: the pretrained model stays"
      echo "$target: pretrained" >> "$OUT/DECISION"
    fi
  done
  log "decided: $(tr '\n' ';' < "$OUT/DECISION")"
fi
date '+%F %T' > "$OUT/DONE"
log "finished (Kumo's fine-tune comparison); GPU $GPU $(used) MiB"
