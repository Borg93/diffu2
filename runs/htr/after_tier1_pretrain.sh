#!/bin/bash
# 11 Dec (CURATION E96): what GPU 2 does when the 500,000-page pretraining ends (about Sun 13 Dec 09:30), so the card
# does not wait for a hand:
#   1. the pretraining's last checkpoint (15,625) must be there; if the training stopped short it is started again
#      from its own command.sh (which resumes from the newest whole checkpoint; never --ignore_data_skip), 3 times at most
#   2. the gold fine-tune, selftrain-finetune2's recipe from that checkpoint (nemotron_parse_selftrain_tier1_finetune.yaml,
#      about 19 h), in after_rl_control.sh's shape: trained by train_pages.sh, the dev CER of every checkpoint beside it
#   3. the 200 test pages read with the checkpoint best by dev CER, scored and compared with E60's reader (6.63 %)
#   4. the same checkpoint on the RL evaluation's pages (Transformers, no 10-gram twice): the 197 test and 115 monitor
#      pages and the 974 dev pages, compared with E60's reader (sft, sft_dev974); the dev pages also as running text
#      (954) and tables (20) apart (dev_without_tables.py)
#   5. speed with the no-repeat rule on the quiet card (runs/htr/hub/speed_norepeat.sh, E98; about 40 min)
#   6. the filler: VL captions for the scans without one (runs/htr/curate/vl_describe_rest.sh; resumable, stop with
#      `docker stop nemotron-vl`). FILLER=0 leaves the card empty instead.
# Each step leaves a mark, so the script can be started again after a reboot or a stop and goes on where it was.
#   tmux new -d -s gpu2next "bash runs/htr/after_tier1_pretrain.sh"     Log: runs/htr/after_tier1_pretrain.log
# WAIT_PID: the pretraining's trainer process (waited for while it lives). GPU 2 only.
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/after_tier1_pretrain.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
L=packages/htr_train/lion_data_prep; C=$L/configs
HFPY=packages/htr_train/envs/nemotron_parse/.venv/bin/python
RLPY=/mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python
PRE=runs/htr/nemotron-parse-selftrain-tier1-pretrain; LAST=$PRE/output/checkpoint-15625
name=nemotron-parse-selftrain-tier1-finetune; spec=$C/nemotron_parse_selftrain_tier1_finetune.yaml
R=runs/htr/$name; TEST=test_read_selftrain_tier1_norepeat10; T=runs/htr/nemotron_parse/$TEST
E2=/mnt/scratch/gabriel/htr/rlvr/eval
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 2)
quiet() { until [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" = 0 ]; do sleep 60; done; }

# 1. the pretraining
if [ -n "${WAIT_PID:-}" ] && grep -aq tier1-pretrain "/proc/$WAIT_PID/cmdline" 2>/dev/null; then
  log "waiting for the pretraining (process $WAIT_PID)"
  while grep -aq tier1-pretrain "/proc/$WAIT_PID/cmdline" 2>/dev/null; do sleep 60; done
  log "the pretraining's process ended"
fi
for try in 1 2 3; do
  [ -f $LAST/model.safetensors ] && break
  log "no checkpoint 15625 (newest: $(ls -d $PRE/output/checkpoint-* 2>/dev/null | sort -V | tail -n 1)): starting the pretraining again from its command.sh (try $try)"
  quiet; bash $PRE/command.sh >> runs/htr/selftrain_tier1_pretrain.log 2>&1
done
[ -f $LAST/model.safetensors ] || { log "STOPPED: the pretraining has no last checkpoint"; exit 1; }
log "pretraining done: $LAST"

# 2. and 3. the gold fine-tune, its dev CER, the test pages
cer() { CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 $HFPY -m diffu_htr_train.nemotron_parse.checkpoint_cer $R --idle $1 2>&1 | grep --line-buffered -v -i 'warn\|deprecat' | sed -u "s/^/[cer] /" >> $LOG; }
if [ ! -e $R/CHAIN_DONE ]; then
  if [ ! -e $R/TRAINED ]; then
    log "$name: training (the dev CER of each checkpoint beside it)"
    GPUS=2 bash $L/train_pages.sh $spec $name >> runs/htr/$name.train.log 2>&1 & TRAIN=$!
    while kill -0 $TRAIN 2>/dev/null; do cer 1; sleep 60; done
    wait $TRAIN || { log "$name: training FAILED (see runs/htr/$name.train.log)"; exit 1; }
    date '+%F %T' > $R/TRAINED; log "$name trained"
  fi
  log "$name: the dev CER of the checkpoints not scored yet"
  cer 1
  last=$(ls -d $R/output/checkpoint-* | sort -V | tail -n 1 | sed 's/.*checkpoint-//')
  grep -q "\"step\":$last," $R/dev_cer.jsonl 2>/dev/null || { log "$name: checkpoint $last has no dev CER"; exit 1; }
  best=$(python3 - "$R" <<'PY'
import json, os, sys
run = sys.argv[1]; rows = [json.loads(l) for l in open(f"{run}/dev_cer.jsonl").read().split("\n") if l.strip()]
rows = [r for r in rows if os.path.exists(f"{run}/output/checkpoint-{r['step']}/model.safetensors")]
print(f"{run}/output/checkpoint-{min(rows, key=lambda r: r['cer'])['step']}")
PY
)
  mkdir -p $T
  log "$name: reading the test pages with $best (best by dev CER)"
  NO_REPEAT_NGRAM=10 CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 timeout 3h $HFPY runs/htr/verify/nemotron_parse_test_read.py "$best" 0 1 $T/pages.jsonl > $T/read.log 2>&1
  log "$name: read $(wc -l < $T/pages.jsonl) of 200 test pages"
  echo "$best" > $T/checkpoint.txt
  COLUMNS=200 packages/htr_train/envs/minicpm/.venv/bin/htr-eval cer $T/pages.jsonl > $T/cer.txt 2>&1
  RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/curate/prototypes/compare_reads.py new=$TEST selftrain=test_read_selftrain2_norepeat10 oldlabels=test_read_trusted_norepeat10 none=test_read_norepeat10 > $T/compare.txt 2>&1
  log "$name: scored: $T/cer.txt, $T/compare.txt"
  date '+%F %T' > $R/CHAIN_DONE
fi
best=$(cat $T/checkpoint.txt)

# 4. the RL evaluation's pages, against E60's reader
if [ ! -e $E2/dev974_tables_apart_sft_vs_tier1ft.txt ]; then
  log "the RL evaluation's pages with $best"
  SKIP=vllm,served runs/htr/rlvr/eval_pilot.sh $best tier1ft > $E2/tier1ft.log 2>&1 || log "eval of test and monitor pages FAILED ($E2/tier1ft.log)"
  DATA=/mnt/scratch/gabriel/htr/rlvr/data_dev_all SPLITS=monitor SKIP=vllm,served runs/htr/rlvr/eval_pilot.sh $best tier1ft_dev974 > $E2/tier1ft_dev974.log 2>&1 || log "eval of the 974 dev pages FAILED ($E2/tier1ft_dev974.log)"
  $RLPY runs/htr/rlvr/compare_eval.py sft tier1ft --json $E2/sft_vs_tier1ft.json > $E2/sft_vs_tier1ft.txt 2>&1
  $RLPY runs/htr/rlvr/compare_eval.py sft_dev974 tier1ft_dev974 --json $E2/dev974_sft_vs_tier1ft.json > $E2/dev974_sft_vs_tier1ft.txt 2>&1
  RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/rlvr/dev_without_tables.py E60=$E2/sft_dev974/reads/hf_norepeat10.monitor.jsonl E96=$E2/tier1ft_dev974/reads/hf_norepeat10.monitor.jsonl > $E2/dev974_tables_apart_sft_vs_tier1ft.tmp 2>&1 \
    && mv $E2/dev974_tables_apart_sft_vs_tier1ft.tmp $E2/dev974_tables_apart_sft_vs_tier1ft.txt
  log "compared: $E2/sft_vs_tier1ft.txt, $E2/dev974_sft_vs_tier1ft.txt, $E2/dev974_tables_apart_sft_vs_tier1ft.txt"
fi

# 5. speed with the no-repeat rule, the card quiet
quiet; log "speed with the no-repeat rule"
bash runs/htr/hub/speed_norepeat.sh >> $LOG 2>&1 || log "the speed run FAILED"

# 6. the filler
if [ "${FILLER:-1}" = 1 ]; then
  quiet; log "filler: VL captions on GPU 2 (stop with: docker stop nemotron-vl)"
  bash runs/htr/curate/vl_describe_rest.sh >> $LOG 2>&1
else log "no filler (FILLER=0): GPU 2 is free"; fi
