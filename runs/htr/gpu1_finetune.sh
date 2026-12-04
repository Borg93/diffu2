#!/bin/bash
# 4 Dec: one of after_rl_control.sh's two fine-tunes on GPU 1 while its owner's job is away (Gabriel 4 Dec: "any
# other gpu that is free you can work on as well?"), so the queue on GPU 2 is a fine-tune shorter. By default arm B:
# nemotron-parse-selftrain-nvidia (CURATION E77). The same steps as after_rl_control.sh's arm(): trained by
# train_pages.sh, the dev CER of every checkpoint beside it, the 200 test pages read with the checkpoint best by dev
# CER, scored and compared; then CHAIN_DONE in the run's folder, which makes the queue skip the arm.
#
# GPU 1 is not ours. Every 20 seconds it looks for a process of another user on GPU 1 and, when one is there, ends
# what it runs at once (the training loses the steps since its newest checkpoint, 250 at most), points the run's
# steps.sh at GPU 2 and exits 3: the queue's arm then resumes the run on GPU 2 from that checkpoint.
# While it lives, runs/htr/NAME.BUSY holds its process id and after_rl_control.sh waits for it instead of training
# the same run twice.
#   tmux new -d -s gpu1 "bash runs/htr/gpu1_finetune.sh"      Log: runs/htr/gpu1_finetune.log
cd /home/gabriel/Desktop/diffu2 || exit 1
GPU=1
LOG=runs/htr/gpu1_finetune.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
L=packages/htr_train/lion_data_prep; C=$L/configs
HFPY=packages/htr_train/envs/nemotron_parse/.venv/bin/python
name=${NAME:-nemotron-parse-selftrain-nvidia}
spec=${SPEC:-$C/nemotron_parse_selftrain_nvidia.yaml}
test=${TESTDIR:-test_read_selftrain_nvidia_norepeat10}
R=runs/htr/$name; T=runs/htr/nemotron_parse/$test

uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
others() {  # processes on GPU 1 that are not ours
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')  # empty: a process of ours that ended since the listing
    [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU; }
groups=()
give_back() {  # the owner is back: end everything of ours on GPU 1, leave the run resumable on GPU 2
  log "another user's process is on GPU $GPU: stopping"
  for g in "${groups[@]}"; do kill -TERM -- "-$g" 2>/dev/null; done
  for _ in $(seq 30); do
    alive=0; for g in "${groups[@]}"; do kill -0 -- "-$g" 2>/dev/null && alive=1; done
    [ $alive = 0 ] && break; sleep 2
  done
  for g in "${groups[@]}"; do kill -KILL -- "-$g" 2>/dev/null; done
  sleep 5
  [ -f $R/steps.sh ] && sed -i "s/^export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=2/" $R/steps.sh
  log "$name: stopped at $(ls -d $R/output/checkpoint-* 2>/dev/null | sort -V | tail -n 1); its steps.sh points at GPU 2; GPU $GPU $(used) MiB"
  exit 3
}
guarded() {  # guarded COMMAND: a bash command line in a process group of its own, watched for GPU 1's owner
  setsid bash -c "$1" & local pid=$!
  groups+=("$pid")
  while kill -0 $pid 2>/dev/null; do
    [ -n "$(others)" ] && give_back
    sleep 20
  done
  wait $pid
}
CER="CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 $HFPY -m diffu_htr_train.nemotron_parse.checkpoint_cer $R --idle 1 2>&1 | grep --line-buffered -v -i 'warn\|deprecat' | sed -u 's/^/[$name cer] /' >> $LOG"

[ -e $R/CHAIN_DONE ] && { log "$name: done before, nothing to do"; exit 0; }
[ -z "$(others)" ] && [ "$(used)" -lt 2000 ] || { log "GPU $GPU is in use ($(used) MiB): not started"; exit 2; }
echo $$ > runs/htr/$name.BUSY
log "$name on GPU $GPU while its owner is away (the queue on GPU 2 waits for runs/htr/$name.BUSY's process)"

if [ ! -e $R/TRAINED ]; then
  [ -f $R/steps.sh ] && sed -i "s/^export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=$GPU/" $R/steps.sh
  log "$name: training (the dev CER of each checkpoint beside it)"
  # RETRIES=0: a training that stops here is not started again by itself on a card that is not ours
  setsid bash -c "RETRIES=0 GPUS=$GPU bash $L/train_pages.sh $spec $name >> runs/htr/$name.train.log 2>&1" & TRAIN=$!
  groups+=("$TRAIN")
  # the scorer, as in after_rl_control.sh: it exits a minute after it has nothing to score
  setsid bash -c "sleep 600; while kill -0 $TRAIN 2>/dev/null; do $CER; sleep 60; done" & SCORE=$!
  groups+=("$SCORE")
  while kill -0 $TRAIN 2>/dev/null; do
    [ -n "$(others)" ] && give_back
    sleep 20
  done
  wait $TRAIN; status=$?
  wait $SCORE 2>/dev/null
  [ $status = 0 ] || { log "$name: training FAILED with $status (see runs/htr/$name.train.log); its steps.sh points at GPU 2 for the queue"; sed -i "s/^export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=2/" $R/steps.sh 2>/dev/null; exit 1; }
  date '+%F %T' > $R/TRAINED; log "$name trained"
fi
log "$name: the dev CER of the checkpoints not scored yet"
guarded "$CER"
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
guarded "NO_REPEAT_NGRAM=10 CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 timeout 3h $HFPY runs/htr/verify/nemotron_parse_test_read.py $best 0 1 $T/pages.jsonl > $T/read.log 2>&1"
log "$name: read $(wc -l < $T/pages.jsonl) of 200 test pages"
echo "$best" > $T/checkpoint.txt
COLUMNS=200 packages/htr_train/envs/minicpm/.venv/bin/htr-eval cer $T/pages.jsonl > $T/cer.txt 2>&1
uv run --with rapidfuzz python runs/htr/curate/prototypes/compare_reads.py new=$test selftrain=test_read_selftrain2_norepeat10 oldlabels=test_read_trusted_norepeat10 none=test_read_norepeat10 > $T/compare.txt 2>&1
log "$name: scored: $T/cer.txt, $T/compare.txt"
date '+%F %T' > $R/CHAIN_DONE
log "finished; GPU $GPU $(used) MiB"
