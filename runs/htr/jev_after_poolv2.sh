#!/usr/bin/env bash
# 8 Dec: Jev left GPU 1 to another person (Gabriel's word). This waits for GPU 2's pool_v2 re-read (pid 260294,
# runs/htr/pool_v2_reread.sh) to end, then scores the rest of the band on GPU 2. jev_band.sh skips the scans its
# folder already holds (808,352 of 1,023,104 when stopped) and itself waits for the card to be free.
#   tmux new-session -d -s jevnext "bash runs/htr/jev_after_poolv2.sh"
set -u
cd /home/gabriel/Desktop/diffu2
while kill -0 260294 2>/dev/null; do sleep 300; done
echo "[$(date '+%F %T')] pool_v2 re-read ended: Jev on GPU 2" | tee -a runs/htr/jev_band.log
GPU=2 ORDER="b a.rev" bash runs/htr/jev_band.sh
