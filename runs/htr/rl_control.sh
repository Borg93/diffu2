#!/bin/bash
# 3 Dec: RL's control (CURATION E72, backlog GPU item 4). Pilot 2b (pilot2b_1125_1641: GRPO, 256 updates of 16 pages on
# 512 pages picked by build_dataset_v2's targeted mining, from the SFT reader) reads the 974 dev pages at 4.56 % CER
# against the SFT reader's 4.76 %. Is that RL's, or would plain supervised fine-tuning on the same 512 pages for the
# same GPU hours do it too? Here: the same start (nemotron-parse-selftrain-finetune2/checkpoint-3000, the record in
# /mnt/scratch/gabriel/htr/rlvr/sft_v2/artifact.json), the same 512 pages with their labels as targets (rl_control_set.py:
# the SFT set's own rows, checked equal to RL's targets and images), the same trainable part (the decoder and its LM
# head; RL's parse_train_scope "decoder"), the same 16 pages an update, and the same wall-clock GPU time as pilot 2b's
# GRPO loop (14,261 s from its first update to its checkpoint 256, history.jsonl; mining not counted). Trained by our
# trainer (htr-train, as E60), layout-weighted cross-entropy as E60 (COORD=10; NVIDIA's plain cross-entropy is COORD=1),
# and RL's own optimiser, read from pilot 2b's training-config.json and history.jsonl: AdamW at a constant 1e-6, no
# warmup, no weight decay, betas 0.9 and 0.999, gradients clipped at 1 (LR, SCHED; the first draft's 3e-6 with a cosine
# was NVIDIA's SFT stage, which RL did not run with). So the two arms differ in what they learn from: a reward on four
# sampled readings a page, or the page's label. The step count that fills the budget is measured first by a short
# probe of the same settings (PROBE_STEPS updates), unless STEPS is given, and taken down to a multiple of 256.
# A checkpoint every 256 updates, the rate being constant: the one at 256 is the control at RL's own exposure (256
# updates of 16 pages, 8 passes over the 512), the last the control at RL's GPU hours. Four of them (256, about 0.4
# and 0.7 of the way, the last) under the four readers on the monitor and test pages; 256 and the last on all 974 dev
# pages, compared with compare_eval.py against sft, pilot 2b at 256 and their dev974 readings.
#
#   tmux new -s gpu2 "bash runs/htr/rl_control.sh"            waits until the pool read ends by itself (no poolread session)
#   tmux new -s gpu2 "NOWAIT=1 bash runs/htr/rl_control.sh"   starts now: pauses the pool read
#   DRY=1 bash runs/htr/rl_control.sh                         builds the set, prints the run htr-train would write; no GPU
# Environment: STEPS (skip the probe), BUDGET_S (14261), LR (1e-6), SCHED (constant), COORD (10), BATCH (16), PROBE_STEPS (30),
# MARK_FILE + MARK_TEXT (wait for this line in this file instead), RESTART (1: start the pool read again at the end).
# GPU (2): the card. On another than GPU 2 (3 Dec, evening: GPUs 0 and 1 are free until 4 Dec 09:00) the pool read
# is neither paused nor started again. Never closed while it trains (the training resumes by its command.sh, never with --ignore_data_skip).
# Log: runs/htr/rl_control.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/rl_control.log; D=runs/htr/rl_control_data
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
E2=/mnt/scratch/gabriel/htr/rlvr/eval; PY=/mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python
V=/mnt/scratch/gabriel/envs/parse_rlvr/venv; export CUDA_HOME=$V/lib/python3.13/site-packages/nvidia/cu13; export PATH=$CUDA_HOME/bin:$V/bin:$PATH
SFT=runs/htr/nemotron-parse-selftrain-finetune2/output/checkpoint-3000
export GPU=${GPU:-2}; [ "$GPU" = 2 ] || export BORROWED=1; BUDGET_S=${BUDGET_S:-14261}; LR=${LR:-1e-6}; SCHED=${SCHED:-constant}; COORD=${COORD:-10}; BATCH=${BATCH:-16}; PROBE_STEPS=${PROBE_STEPS:-30}; EVERY=256
STAMP=$(date +%m%d-%H%M); NAME=rl-control-$STAMP; EV=rlctl_$(date +%m%d_%H%M)
# A control begun and not ended (a reboot, a stop) goes on under its own name and step count, which $D/STATE holds:
# train_pages.sh then resumes the run from its command.sh. One that ran to its end ($D/DONE) is not run again.
if [ "${DRY:-0}" != 1 ]; then
  [ -e $D/DONE ] && { log "the control ran to its end before ($(cat $D/DONE)): nothing to do"; exit 0; }
  [ -s $D/STATE ] && { read -r NAME EV STEPS < $D/STATE; log "going on with $NAME ($STEPS steps), begun before"; }
fi

# spec NAME STEPS SAVE_STEPS REPORT: the run's htr-train YAML (decoder only, from the SFT checkpoint, the 512 pages)
spec() {
  local save="save_strategy: steps\n  save_steps: $3\n  save_total_limit: $(( $3 > 0 ? ($2 + $3 - 1) / $3 : 1 ))"
  [ "$3" = 0 ] && save="save_strategy: \"no\""
  printf '%b\n' "# Written by runs/htr/rl_control.sh: RL's control (CURATION E72); see that script.
name: $1
description: \"RL's control: the SFT reader fine-tuned on pilot 2b's 512 RL pages, decoder only, lr $LR $SCHED, $2 steps\"
job:
  kind: nemotron-parse
  model: {repo: $PWD/$SFT}
  freeze_vision_encoder: true
  freeze_adapter: true
  coordinate_weight: $COORD
  activation_checkpointing: true
  bf16: true
  learning_rate: $LR
  max_steps: $2
  global_batch: $BATCH
  per_device_batch: 4
  lr_scheduler: $SCHED
  warmup_ratio: 0.0
  weight_decay: 0.0
  adam_beta1: 0.9
  adam_beta2: 0.999
  max_grad_norm: 1.0
  seed: 42
  data_seed: 42
  dataloader_num_workers: 8
  eval_strategy: \"no\"
  $save
  logging_steps: 10
  report_to: $4
data:
  train: [{path: $PWD/$D/rl_control.train.jsonl}]
resources: {gpus_per_node: 1, need_gb: 60, hours: 6}" > $D/$1.yaml
}

log "building the 512-page set (CPU)"
python3 runs/htr/rl_control_set.py >> $LOG 2>&1 || { log "the set was not built"; exit 1; }
if [ "${DRY:-0}" = 1 ]; then
  spec $NAME "${STEPS:-1536}" $EVERY trackio
  CUDA_VISIBLE_DEVICES="" HTR_TRAIN_LOCAL_GPUS=2 uv run htr-train render $D/$NAME.yaml --where local; rm -f $D/$NAME.yaml; exit 0
fi

if [ "${NOWAIT:-0}" != 1 ]; then
  if [ -n "${MARK_FILE:-}" ]; then log "waiting for '$MARK_TEXT' in $MARK_FILE"; until grep -q "$MARK_TEXT" "$MARK_FILE" 2>/dev/null; do sleep 60; done
  else log "waiting for the pool read to end (tmux poolread)"; while tmux has-session -t =poolread 2>/dev/null; do sleep 60; done; fi
fi
if [ "$GPU" = 2 ]; then
  log "pausing the pool read: pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages"
  tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 60
fi
log "GPU $GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU)"

restart() {
  [ "$GPU" = 2 ] || return 0
  [ "${RESTART:-1}" = 1 ] || { log "the pool read is not started again (RESTART=0)"; return; }
  sleep 30; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
}

if [ -z "${STEPS:-}" ]; then
  P=rl-control-probe-$STAMP; spec $P $PROBE_STEPS 0 none
  log "probe: $PROBE_STEPS steps of the same settings ($P)"
  RETRIES=0 GPUS=$GPU bash packages/htr_train/lion_data_prep/train_pages.sh $D/$P.yaml $P > $D/$P.log 2>&1
  RUNTIME=$(grep -o "'train_runtime': '\?[0-9.eE+-]*" $D/$P.log | tail -n 1 | sed "s/.*: '\?//" | python3 -c "import sys; t = sys.stdin.read().strip(); print(float(t) if t else '')" 2>/dev/null)
  log "probe, as the trainer says: $(grep -o "trainable parameters by part: {[^}]*}" $D/$P.log | tail -n 1); $(grep -o "training pages: [^\\]*" $D/$P.log | tail -n 1 | cut -c1-80)"
  [ -n "$RUNTIME" ] || { log "probe FAILED (no train_runtime): $(tail -n 3 $D/$P.log | cut -c1-300)"; restart; exit 1; }
  STEPS=$(python3 -c "import sys; r, n, b = map(float, sys.argv[1:]); print(int(b / (r / n)))" $RUNTIME $PROBE_STEPS $BUDGET_S)
  log "probe: $RUNTIME s for $PROBE_STEPS steps ($(python3 -c "print(round($RUNTIME / $PROBE_STEPS, 2))") s a step): $STEPS steps fill $BUDGET_S s"
fi
STEPS=$(( STEPS / EVERY * EVERY )); [ $STEPS -ge $EVERY ] || STEPS=$EVERY
POINTS=$(python3 -c "import math, sys; n = int(sys.argv[1]) // int(sys.argv[2]); print(*[int(sys.argv[2]) * k for k in sorted({1, math.ceil(0.4 * n), math.ceil(0.7 * n), n})])" $STEPS $EVERY)
spec $NAME $STEPS $EVERY trackio; echo "$NAME $EV $STEPS" > $D/STATE
log "training $NAME: $STEPS steps of $BATCH pages ($(( STEPS * BATCH / 512 )) passes over the 512), lr $LR $SCHED, a checkpoint every $EVERY; to be read at: $POINTS"
T0=$(date +%s)
if GPUS=$GPU bash packages/htr_train/lion_data_prep/train_pages.sh $D/$NAME.yaml $NAME > $D/$NAME.train.log 2>&1; then
  log "trained in $(( ($(date +%s) - T0) / 60 )) min (pilot 2b's GRPO loop: $(( BUDGET_S / 60 )) min)"
  ev() { log "eval $2"; runs/htr/rlvr/eval_pilot.sh "$1" "$2" > $E2/$2.log 2>&1 && log "eval $2 done" || log "eval $2 FAILED: $(tail -n 3 $E2/$2.log | cut -c1-300)"; }
  R=runs/htr/$NAME/output
  for s in $POINTS; do ev $R/checkpoint-$s ${EV}_s$s; done
  for s in $POINTS; do
    $PY runs/htr/rlvr/compare_eval.py sft ${EV}_s$s --json $E2/sft_vs_${EV}_s$s.json > $E2/sft_vs_${EV}_s$s.txt 2>&1
    $PY runs/htr/rlvr/compare_eval.py pilot2b_1125_1641_s256 ${EV}_s$s --json $E2/pilot2b_s256_vs_${EV}_s$s.json > $E2/pilot2b_s256_vs_${EV}_s$s.txt 2>&1
  done
  DEV="$EVERY"; [ $STEPS -gt $EVERY ] && DEV="$EVERY $STEPS"
  for STEPS in $DEV; do
  log "eval ${EV}_s$STEPS on all 974 dev pages"
  DATA=/mnt/scratch/gabriel/htr/rlvr/data_dev_all SPLITS=monitor SKIP=vllm,served runs/htr/rlvr/eval_pilot.sh $R/checkpoint-$STEPS ${EV}_s${STEPS}_dev974 > $E2/${EV}_s${STEPS}_dev974.log 2>&1 || log "dev974 FAILED: $(tail -n 3 $E2/${EV}_s${STEPS}_dev974.log | cut -c1-300)"
  for base in sft_dev974 pilot2b_s256_dev974; do
    $PY runs/htr/rlvr/compare_eval.py $base ${EV}_s${STEPS}_dev974 --json $E2/dev974_${base%_dev974}_vs_${EV}_s$STEPS.json > $E2/dev974_${base%_dev974}_vs_${EV}_s$STEPS.txt 2>&1
  done
  done
  log "compared: $E2/sft_vs_${EV}_s*.txt, $E2/pilot2b_s256_vs_${EV}_s*.txt, $E2/dev974_*_vs_${EV}_s*.txt"
  echo "$(date '+%F %T') $NAME $EV" > $D/DONE
else log "training FAILED: $(tail -n 5 $D/$NAME.train.log | cut -c1-300)"; fi
restart
