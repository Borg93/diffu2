#!/usr/bin/env bash
# The test pages cut at the fold (CURATION E85), read once more by the five readers the fine-tunes were compared
# with, then scored beside their readings of the pages as they were cut before. About 40 minutes on GPU 2.
#   bash runs/htr/test_recut_read.sh
# A reader whose pages are all read is passed over, so a second start goes on where the first stopped.
cd /home/gabriel/Desktop/diffu2 || exit 1
GPU=${GPU:-2}
SET=${SET:-data/htr/nemotron_parse_pages_foldcut200}
LOG=runs/htr/test_recut_read.log
PY=packages/htr_train/envs/nemotron_parse/.venv/bin/python
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
pages=$(wc -l < $SET.test.jsonl)
log "the test pages cut at the fold: $pages pages of $SET, on GPU $GPU"
while read -r name ckpt; do
  T=runs/htr/nemotron_parse/test_read_foldcut_$name; mkdir -p $T
  if [ "$(wc -l < $T/pages.jsonl 2>/dev/null)" = "$pages" ]; then log "$name: read before"; continue; fi
  if [ ! -f "$ckpt/model.safetensors" ]; then log "$name: no checkpoint at $ckpt, passed over"; continue; fi
  SET=$SET NO_REPEAT_NGRAM=10 CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 timeout 1h $PY runs/htr/verify/nemotron_parse_test_read.py "$ckpt" 0 1 $T/pages.jsonl > $T/read.log 2>&1
  echo "$ckpt" > $T/checkpoint.txt
  log "$name: read $(wc -l < $T/pages.jsonl) of $pages pages with $ckpt"
done <<'READERS'
none runs/htr/nemotron-parse-all/output/checkpoint-3094
oldlabels runs/htr/nemotron-parse-trusted-finetune/output/checkpoint-3094
selftrain runs/htr/nemotron-parse-selftrain-finetune2/output/checkpoint-3000
e76 runs/htr/nemotron-parse-trusted-finetune2/output/checkpoint-3000
e77 runs/htr/nemotron-parse-selftrain-nvidia/output/checkpoint-2250
READERS
uv run --with rapidfuzz python runs/htr/curate/prototypes/test_recut_scores.py > runs/htr/nemotron_parse/test_recut_scores.txt 2>&1
log "scored: runs/htr/nemotron_parse/test_recut_scores.txt"
