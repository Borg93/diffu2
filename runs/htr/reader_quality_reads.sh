#!/bin/bash
# 7 Dec: E89's two reads of the 1,171 held-out pages on GPU 2, then the features and the fits on the CPU
# (CURATION E89; Gabriel 7 Dec "Looks good": GPU 2 after the RL run for a few hours).
#   1. our reader again, keeping every token's probability (reader_quality_probs.py; about 25 minutes)
#   2. LightOnOCR-3 fine-tuned on the ground truth as a second reader (reader_quality_second.py; a few hours)
#   3. reader_quality_confidence.py, then reader_quality_fit.py (LightGBM, then Kumo) on the CPU
# Waits for the RL training itself to end (the line "ended:" or "FAILED" of rl_full.log, or rl_full.sh gone); its
# evaluations after that are greedy reads whose scores do not depend on what else the GPU holds, and each read here
# starts only with 30 GB of GPU 2 free. Both reads append, so a stopped run goes on when this is started again.
#   tmux new -d -s rq 'bash runs/htr/reader_quality_reads.sh'      Log: runs/htr/reader_quality_reads.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/reader_quality_reads.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
Q=/mnt/scratch/gabriel/htr/reader_quality; P=runs/htr/curate/prototypes; TAG=${TAG:-1207}
VIEW=/mnt/scratch/gabriel/htr/rlvr/eval/sft_dev974/view
SECOND=runs/htr/lightonocr3-all/output/checkpoint-3094
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 2; }
room() { for _ in $(seq 360); do [ "$(free)" -ge 30000 ] && return 0; sleep 10; done; return 1; }
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1
until grep -q -E 'full_1206_2231 (ended|FAILED)' runs/htr/rl_full.log || ! pgrep -f 'bash runs/htr/rl_full[.]sh' > /dev/null; do sleep 60; done
log "the RL training is over; GPU 2 has $(free) MiB free"
room || { log "GPU 2 has under 30 GB free after an hour ($(free) MiB): not started"; exit 1; }
log "read 1: our reader with its token probabilities"
packages/htr_train/envs/nemotron_parse/.venv/bin/python $P/reader_quality_probs.py $Q/pages_1207.jsonl $VIEW $Q/probs_$TAG.jsonl > $Q/probs_$TAG.log 2>&1 \
  && log "read 1 done: $(wc -l < $Q/probs_$TAG.jsonl) pages" || log "read 1 FAILED: $(tail -n 3 $Q/probs_$TAG.log | cut -c1-300)"
room || { log "GPU 2 has under 30 GB free after an hour ($(free) MiB): the second reader not started"; exit 1; }
log "read 2: LightOnOCR-3 as the second reader"
packages/htr_train/envs/minicpm/.venv/bin/python $P/reader_quality_second.py $Q/pages_1207.jsonl $SECOND $Q/second_$TAG.jsonl > $Q/second_$TAG.log 2>&1 \
  && log "read 2 done: $(wc -l < $Q/second_$TAG.jsonl) pages" || log "read 2 FAILED: $(tail -n 3 $Q/second_$TAG.log | cut -c1-300)"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16
PYTHONPATH=/mnt/scratch/gabriel/src/Nemotron/src:$P /mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python $P/reader_quality_confidence.py \
  $Q/table_writing_1207.parquet $Q/probs_$TAG.jsonl $Q/table_confidence_$TAG.parquet $Q/second_$TAG.jsonl > $Q/confidence_$TAG.log 2>&1 \
  && log "features: $(tail -n 1 $Q/confidence_$TAG.log | cut -c1-300)" || { log "features FAILED: $(tail -n 3 $Q/confidence_$TAG.log | cut -c1-300)"; exit 1; }
for model in lgb kumo; do
  nice -n 10 /mnt/scratch/gabriel/envs/sdm/bin/python $P/reader_quality_fit.py $Q/table_confidence_$TAG.parquet $Q/${model}_confidence_$TAG.parquet $model > $Q/${model}_confidence_$TAG.log 2>&1 \
    && log "fit $model done: $Q/${model}_confidence_$TAG.log" || log "fit $model FAILED: $(tail -n 3 $Q/${model}_confidence_$TAG.log | cut -c1-300)"
done
log "finished"
