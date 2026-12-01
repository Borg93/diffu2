#!/bin/bash
# 1 Dec: GPU 2 after the generator's tests (E75 closed for one GPU): RL pilot 3 (E72: pilot 2b's settings with the
# rewards not divided by their spread, grpo_htr_v3.yaml; the backlog's GPU item 3, prepared 26 Nov), about 5 hours,
# then its checkpoints at 64, 128, 192 and 256 under the four readers on the monitor and test pages, checkpoint 256 on
# all 974 dev pages against SFT, pilot 2b's 256 and pilot 4's 192, then the pool read again (pool_v4, pool_v5: the
# reader's reading and disagreement of every page, feature F2). Waits for sglang_disagg2_test.sh to end and pauses the
# pool read it restarts. Run in tmux gpu2 (never closed while the pilot trains). Log: runs/htr/rlvr_queue5.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*"; }
E2=/mnt/scratch/gabriel/htr/rlvr/eval; R=/mnt/scratch/gabriel/htr/rlvr/runs; PY=/mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python
V=/mnt/scratch/gabriel/envs/parse_rlvr/venv; export CUDA_HOME=$V/lib/python3.13/site-packages/nvidia/cu13; export PATH=$CUDA_HOME/bin:$V/bin:$PATH
until grep -q "finished (disagg2 test)" runs/htr/moss_bench_quant.log 2>/dev/null; do sleep 20; done
sleep 100; log "pausing the pool read: pool_v4 $(wc -l < runs/htr/curate/pool_read/pool_v4_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 60
log "GPU 2: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
ev() { log "eval $2"; runs/htr/rlvr/eval_pilot.sh "$1" "$2" > $E2/$2.log 2>&1 && log "eval $2 done" || log "eval $2 FAILED: $(tail -n 3 $E2/$2.log | cut -c1-300)"; }
P=pilot3_$(date +%m%d_%H%M); log "pilot 3: $P"
if PROFILE=pilot2 CONFIG=runs/htr/rlvr/grpo_htr_v3.yaml bash runs/htr/rlvr/run_rlvr.sh $P > /dev/null 2>&1; then
  log "pilot 3 ended"
  for s in 64 128 192 256; do ev $R/$P/checkpoints/step_$s/policy/weights/model/consolidated ${P}_s$s; done
  for s in 64 128 192 256; do $PY runs/htr/rlvr/compare_eval.py sft ${P}_s$s --json $E2/sft_vs_${P}_s$s.json > $E2/sft_vs_${P}_s$s.txt 2>&1; done
  log "eval ${P}_s256 on all 974 dev pages"
  DATA=/mnt/scratch/gabriel/htr/rlvr/data_dev_all SPLITS=monitor SKIP=vllm,served runs/htr/rlvr/eval_pilot.sh $R/$P/checkpoints/step_256/policy/weights/model/consolidated ${P}_s256_dev974 > $E2/${P}_s256_dev974.log 2>&1 || log "dev974 FAILED: $(tail -n 3 $E2/${P}_s256_dev974.log | cut -c1-300)"
  for base in sft_dev974 pilot2b_s256_dev974 pilot4_t03_1127_0841_s192_dev974; do
    $PY runs/htr/rlvr/compare_eval.py $base ${P}_s256_dev974 --json $E2/dev974_${base%_dev974}_vs_${P}_s256.json > $E2/dev974_${base%_dev974}_vs_${P}_s256.txt 2>&1
  done
  log "compared: $E2/sft_vs_${P}_s*.txt, $E2/dev974_*_vs_${P}_s256.txt"
else log "pilot 3 FAILED: $(tail -n 5 $R/$P.log | cut -c1-300)"; fi
sleep 30; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
