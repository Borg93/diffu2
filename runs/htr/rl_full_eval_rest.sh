#!/bin/bash
# 7 Dec: the two evaluations of the full-size RL run (CURATION E81) that failed at 16:12. Their offline vLLM reader
# asks for 0.92 of GPU 2's memory at its start, and E89's second reader (10.6 GB), which I had started beside the
# evaluations, held too much of it. Here checkpoints 768 and 1,024 are read by the two readers that need little
# (Transformers, and the served vLLM at a quarter of the card), scored, and compared with the SFT reader. The offline
# vLLM reads of the two are still owed: eval_pilot.sh without SKIP, on a GPU 2 with 88 GiB free, fills them in.
#   tmux new -d -s rleval 'bash runs/htr/rl_full_eval_rest.sh'      Log: runs/htr/rl_full.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/rl_full.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
E2=/mnt/scratch/gabriel/htr/rlvr/eval; R=/mnt/scratch/gabriel/htr/rlvr/runs; PY=/mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python
V=/mnt/scratch/gabriel/envs/parse_rlvr/venv; export CUDA_HOME=$V/lib/python3.13/site-packages/nvidia/cu13; export PATH=$CUDA_HOME/bin:$V/bin:$PATH
P=full_1206_2231
for s in 768 1024; do
  log "eval ${P}_s$s again, without the offline vLLM reader"
  SKIP=vllm runs/htr/rlvr/eval_pilot.sh $R/$P/checkpoints/step_$s/policy/weights/model/consolidated ${P}_s$s > $E2/${P}_s$s.rest.log 2>&1 \
    && log "eval ${P}_s$s done (Transformers and served)" || log "eval ${P}_s$s FAILED again: $(tail -n 3 $E2/${P}_s$s.rest.log | cut -c1-300)"
  $PY runs/htr/rlvr/compare_eval.py sft ${P}_s$s --json $E2/sft_vs_${P}_s$s.json > $E2/sft_vs_${P}_s$s.txt 2>&1
done
log "finished (the two evaluations again)"
