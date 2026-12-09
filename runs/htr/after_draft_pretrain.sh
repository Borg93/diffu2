#!/bin/bash
# 9 Dec (Gabriel: "Why not train on gpu here?"; labels: our reader's readings): GPU 2 goes from the draft run
# (train_more.sh, E95) to the first large pretraining (E96). Waits until (1) the draft run has ended (its last line
# "the VL describer started again") and (2) the self-training tier is built (selftrain_tier1/counts.json), then
# stops GPU 2's VL describer (it resumes from its own file later: vl_describe_rest.sh), and starts the run with
# htr-train launch --where local in tmux session gpu2.
#   tmux new -d -s afterdraft2 "bash runs/htr/after_draft_pretrain.sh"      Log: runs/htr/after_draft_pretrain.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/htr/after_draft_pretrain.log; }
SET=/mnt/scratch/gabriel/htr/selftrain_tier1; RUN=runs/htr/nemotron-parse-selftrain-tier1-pretrain
CONFIG=packages/htr_train/lion_data_prep/configs/nemotron_parse_selftrain_tier1_pretrain.yaml
log "waiting for the draft run and the set"
until tail -n 1 /mnt/scratch/gabriel/htr/draft/more.log | grep -q -E 'started again|FAILED' && [ -s $SET/counts.json ]; do sleep 60; done
log "draft run: $(tail -n 1 /mnt/scratch/gabriel/htr/draft/more.log)"
log "set: $(tr -d '\n' < $SET/counts.json | cut -c1-300)"
[ "$(wc -l < $SET/pages.jsonl)" -ge 490000 ] || { log "FAILED: the set is short"; exit 1; }
sleep 120  # the draft script's session closes and the describer's container is known to docker before it is stopped
tmux has-session -t =gpu2 2>/dev/null && { log "FAILED: session gpu2 is still there"; exit 1; }
docker stop nemotron-vl > /dev/null 2>&1; sleep 30
tmux kill-session -t =gpu2vl 2>/dev/null
timeout 10 nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tee -a runs/htr/after_draft_pretrain.log
# htr-train launch --where local writes the run's folder and runs it in the foreground (bash command.sh); a later
# start after a stop or reboot is bash $RUN/command.sh, which resumes from the last checkpoint (never --ignore_data_skip)
tmux new-session -d -s gpu2 "cd /home/gabriel/Desktop/diffu2 && HTR_TRAIN_LOCAL_GPUS=2 uv run htr-train launch --where local $CONFIG 2>&1 | tee -a runs/htr/selftrain_tier1_pretrain.log"
log "pretraining started in tmux gpu2 ($RUN)"
