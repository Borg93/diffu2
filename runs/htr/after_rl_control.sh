#!/bin/bash
# 3 Dec: the two fine-tunes after RL's control on GPU 2, in after_selftrain2.sh's shape (CURATION backlog GPU items 8, 7).
#   A. nemotron-parse-trusted-finetune2 (nemotron_parse_trusted_finetune2.yaml): E60's old-label arm again, fairly:
#      selftrain-finetune2's recipe line for line, from the old-label pretraining's LAST checkpoint (4374 of 4374).
#   B. nemotron-parse-selftrain-nvidia (nemotron_parse_selftrain_nvidia.yaml): selftrain-finetune2 with NVIDIA's lr
#      3e-6 reached without warmup and plain cross-entropy (coordinate_weight 1).
# For each: trained by train_pages.sh (it resumes from the run's command.sh, never with --ignore_data_skip); the dev CER
# of every checkpoint (diffu_htr_train.nemotron_parse.checkpoint_cer: 115 pages of the 5 dev volumes, Transformers, no
# 10-gram twice; about 530 s a checkpoint) scored BESIDE the training as E60's cerwatch did (its 21.7 s a step was
# measured with it running), then once more after the training for any checkpoint not scored yet; then the 200 test
# pages read with the checkpoint best by dev CER, scored by htr-eval and compared with compare_reads.py against the
# self-training reader (6.63 %), E38's old-label reader (6.92 %) and no pretraining (7.55 %).
#
#   tmux new -s gpu2 "NOWAIT=1 bash runs/htr/after_rl_control.sh"   starts now: pauses the pool read
#   tmux new -s gpu2 "bash runs/htr/after_rl_control.sh"            waits for MARK_TEXT in MARK_FILE (default: RL's
#                                       control's last line, 'pool read started again' in runs/htr/rl_control.log)
# While it waits in a session named gpu2, gpu_keeper.sh will not restart a pool read that dies (see after_pool.sh);
# prefer appending it to RL's control: "NOWAIT=1 RESTART=0 bash runs/htr/rl_control.sh; NOWAIT=1 bash runs/htr/after_rl_control.sh".
# After a reboot or a stop: start it again the same way with NOWAIT=1. A fine-tune whose run folder holds TRAINED is not
# trained again, one that holds CHAIN_DONE is skipped whole; an unfinished one resumes from its newest whole checkpoint
# (train_pages.sh -> command.sh), the dev CER from the checkpoints not scored yet. ONLY=A or ONLY=B runs one of them.
# Environment: NOWAIT, MARK_FILE, MARK_TEXT, RESTART (1), ONLY. GPU 2 only. Log: runs/htr/after_rl_control.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/after_rl_control.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
L=packages/htr_train/lion_data_prep; C=$L/configs
HFPY=packages/htr_train/envs/nemotron_parse/.venv/bin/python
MARK_FILE=${MARK_FILE:-runs/htr/rl_control.log}; MARK_TEXT=${MARK_TEXT:-pool read started again}

if [ "${NOWAIT:-0}" != 1 ]; then
  log "waiting for '$MARK_TEXT' in $MARK_FILE"; until grep -q "$MARK_TEXT" "$MARK_FILE" 2>/dev/null; do sleep 60; done
fi
if tmux has-session -t =poolread 2>/dev/null; then
  log "pausing the pool read: pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages"
  tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 60
fi
log "GPU 2: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"

# cer RUN IDLE: score the run's checkpoints on the dev draw (resumable: dev_reads/step-N.jsonl marks a scored one)
cer() { CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 $HFPY -m diffu_htr_train.nemotron_parse.checkpoint_cer runs/htr/$1 --idle $2 2>&1 | grep --line-buffered -v -i 'warn\|deprecat' | sed -u "s/^/[$1 cer] /" >> $LOG; }

# arm NAME CONFIG TESTDIR: train, dev CER, test read, score, compare
arm() {
  local name=$1 spec=$2 T=runs/htr/nemotron_parse/$3 R=runs/htr/$1 busy=runs/htr/$1.BUSY
  # 4 Dec: gpu1_finetune.sh may run this arm on GPU 1 while that card's owner is away: wait for it, never train twice
  while [ -e $busy ] && grep -q gpu1_finetune "/proc/$(cat $busy)/cmdline" 2>/dev/null; do
    log "$name: gpu1_finetune.sh works on it (process $(cat $busy)): waiting"; sleep 300
  done
  [ -e $R/CHAIN_DONE ] && { log "$name: done before, skipped"; return 0; }
  if [ ! -e $R/TRAINED ]; then
    log "$name: training (the dev CER of each checkpoint beside it)"
    # a run begun on GPU 1 and given back resumes here: its steps.sh names the card
    [ -f $R/steps.sh ] && sed -i 's/^export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=2/' $R/steps.sh
    GPUS=2 bash $L/train_pages.sh $spec $name >> runs/htr/$name.train.log 2>&1 & TRAIN=$!
    # The scorer exits a minute after it has nothing to score, so it never holds GPU 2 while train_pages.sh waits
    # for a free GPU before a retry (a scorer that lived on would hold a CUDA context and block that retry forever).
    while kill -0 $TRAIN 2>/dev/null; do cer $name 1; sleep 60; done
    wait $TRAIN; status=$?
    [ $status = 0 ] || { log "$name: training FAILED (see runs/htr/$name.train.log)"; return 1; }
    date '+%F %T' > $R/TRAINED; log "$name trained"
  fi
  log "$name: the dev CER of the checkpoints not scored yet"
  cer $name 1
  local last; last=$(ls -d $R/output/checkpoint-* | sort -V | tail -n 1 | sed 's/.*checkpoint-//')
  grep -q "\"step\":$last," $R/dev_cer.jsonl 2>/dev/null || { log "$name: checkpoint $last has no dev CER"; return 1; }
  local best; best=$(python3 - "$R" <<'PY'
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
  uv run --with rapidfuzz python runs/htr/curate/prototypes/compare_reads.py new=$3 selftrain=test_read_selftrain2_norepeat10 oldlabels=test_read_trusted_norepeat10 none=test_read_norepeat10 > $T/compare.txt 2>&1
  log "$name: scored: $T/cer.txt, $T/compare.txt"
  date '+%F %T' > $R/CHAIN_DONE
}

[ "${ONLY:-A}" = B ] || arm nemotron-parse-trusted-finetune2 $C/nemotron_parse_trusted_finetune2.yaml test_read_trusted2_norepeat10
[ "${ONLY:-B}" = A ] || arm nemotron-parse-selftrain-nvidia $C/nemotron_parse_selftrain_nvidia.yaml test_read_selftrain_nvidia_norepeat10

if [ "${RESTART:-1}" = 1 ]; then
  sleep 30; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
else log "the pool read is not started again (RESTART=0)"; fi
