#!/bin/bash
# 4 Dec: the full-size RL run (CURATION E81; Gabriel 4 Dec: "Sure" to one run about four times the pilot's size,
# before the filler). Pilot 2b's settings (the best pilot: 4.76 -> 4.56 % on the 974 dev pages, and RL's control
# showed the gain is RL's), four times as large: 8,192 candidate pages mined, 2,048 selected, 1,024 updates of 16 pages
# (grpo_htr_full.yaml, stage_full.yaml). Expected from pilot 2b's times: mining about 2.3 hours, the updates 15.8,
# then the evaluation: about 21 hours in all.
# Then: checkpoints 256, 512, 768 and 1,024 under the four readers on the monitor and test pages against the SFT
# reader, and 512 and 1,024 on all 974 dev pages against SFT and pilot 2b's 256 (compare_eval.py).
# The question it answers: does the gain grow with more pages and updates (pilot 2b: +0.20 points, 0.12 to 0.29)?
#
# GPU 2 only (run_rlvr.sh), in the queue's tmux gpu2 (never closed while it trains): pool_v2_reread.sh calls
# before_filler.sh, which calls this. A run is never appended to: after a stop it starts again under a new name, and
# one that ran to its end ($MARK) is not run again.
#   bash runs/htr/rl_full.sh          Log: runs/htr/rl_full.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/rl_full.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
E2=/mnt/scratch/gabriel/htr/rlvr/eval; R=/mnt/scratch/gabriel/htr/rlvr/runs; PY=/mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python
V=/mnt/scratch/gabriel/envs/parse_rlvr/venv; export CUDA_HOME=$V/lib/python3.13/site-packages/nvidia/cu13; export PATH=$CUDA_HOME/bin:$V/bin:$PATH
MARK=$R/FULL_DONE
[ -e $MARK ] && { log "the full-size run ran to its end before ($(cat $MARK)): nothing to do"; exit 0; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2; }
for _ in $(seq 120); do [ "$(used)" -lt 2000 ] && break; sleep 10; done
[ "$(used)" -lt 2000 ] || { log "GPU 2 is not free after 20 minutes ($(used) MiB): not started"; exit 1; }
ev() { log "eval $2"; runs/htr/rlvr/eval_pilot.sh "$1" "$2" > $E2/$2.log 2>&1 && log "eval $2 done" || log "eval $2 FAILED: $(tail -n 3 $E2/$2.log | cut -c1-300)"; }
P=full_$(date +%m%d_%H%M); log "the full-size run: $P (8,192 candidates, 2,048 pages, 1,024 updates); GPU 2 $(used) MiB"
if PROFILE=full CONFIG=runs/htr/rlvr/grpo_htr_full.yaml bash runs/htr/rlvr/run_rlvr.sh $P > /dev/null 2>&1; then
  log "$P ended: $(grep -o 'RL pages: {.\{0,260\}' $R/$P.log | head -n 1)"
  for s in 256 512 768 1024; do ev $R/$P/checkpoints/step_$s/policy/weights/model/consolidated ${P}_s$s; done
  for s in 256 512 768 1024; do $PY runs/htr/rlvr/compare_eval.py sft ${P}_s$s --json $E2/sft_vs_${P}_s$s.json > $E2/sft_vs_${P}_s$s.txt 2>&1; done
  for s in 512 1024; do
    log "eval ${P}_s$s on all 974 dev pages"
    DATA=/mnt/scratch/gabriel/htr/rlvr/data_dev_all SPLITS=monitor SKIP=vllm,served runs/htr/rlvr/eval_pilot.sh $R/$P/checkpoints/step_$s/policy/weights/model/consolidated ${P}_s${s}_dev974 > $E2/${P}_s${s}_dev974.log 2>&1 || log "dev974 at $s FAILED: $(tail -n 3 $E2/${P}_s${s}_dev974.log | cut -c1-300)"
    for base in sft_dev974 pilot2b_s256_dev974; do
      $PY runs/htr/rlvr/compare_eval.py $base ${P}_s${s}_dev974 --json $E2/dev974_${base%_dev974}_vs_${P}_s$s.json > $E2/dev974_${base%_dev974}_vs_${P}_s$s.txt 2>&1
    done
  done
  log "compared: $E2/sft_vs_${P}_s*.txt, $E2/dev974_*_vs_${P}_s*.txt"
  echo "$P $(date '+%F %T')" > $MARK
else log "$P FAILED or was stopped: $(tail -n 5 $R/$P.log | cut -c1-300 | tr '\n' ';')"; fi
log "finished (the full-size RL run); GPU 2 $(used) MiB"
