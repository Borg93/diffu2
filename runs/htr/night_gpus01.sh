#!/bin/bash
# 3 Dec, night: what GPUs 0 and 1 do until they are given back on 4 Dec 09:00 (release_gpus.sh stops what is left at
# 08:40). After the three-GPU check (tmux quant3):
#   1. more of SGLang on two GPUs (sglang_two_gpu.sh): the front and a further denoiser over all 40 pages; the same
#      with four actors (two pages at a denoiser at once), 12 pages; the two passes of a step on a GPU each, 40 pages
#   2. then, side by side: RL's control on GPU 0 (rl_control.sh, E72, about 6 hours), and KumoTabular's long
#      fine-tune on GPU 1 (kumo_finetune_gpu.sh, E80: both targets, 200 steps, two learning rates, about 2 hours;
#      weights for the pool scoring only if it wins beyond noise)
# Both of 2 are in after_pool.sh's queue for GPU 2 too: done here, they are skipped there (their DONE files).
#   tmux new -d -s night "bash runs/htr/night_gpus01.sh"       Log: runs/htr/night_gpus01.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/htr/night_gpus01.log; }
while tmux has-session -t =quant3 2>/dev/null; do sleep 10; done
log "two GPUs, 40 pages"; ONLY=TWO PAGES_TWO=40 TAG=_40 bash runs/htr/sglang_two_gpu.sh > /dev/null 2>&1
log "two GPUs, four actors"; ONLY=TWO PAGES_TWO=12 ACTORS_TWO=4 TAG=_4actors bash runs/htr/sglang_two_gpu.sh > /dev/null 2>&1
log "the two passes on a GPU each, 40 pages"; ONLY=CFG PAGES_CFG=40 TAG=_40 bash runs/htr/sglang_two_gpu.sh > /dev/null 2>&1
log "measurements done: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0,1 | tr '\n' ';') starting RL's control on GPU 0 (tmux gpu0) and Kumo's fine-tune on GPU 1 (tmux gpu1)"
tmux has-session -t =gpu0 2>/dev/null || tmux new-session -d -s gpu0 "GPU=0 NOWAIT=1 bash runs/htr/rl_control.sh"
tmux has-session -t =gpu1 2>/dev/null || tmux new-session -d -s gpu1 "GPU=1 TARGETS='bad cer_matched' LRS='1e-6 3e-6' STEPS=200 EVERY=10 BUDGET=2400 DECIDE=1 OUT=/mnt/scratch/gabriel/htr/quality/finetune_long bash runs/htr/kumo_finetune_gpu.sh"
