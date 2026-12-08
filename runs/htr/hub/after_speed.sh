#!/bin/bash
# 8 Dec: when the speed run (tmux gpu2, speed_all.sh) ends, GPU 2 goes back to pool_v2's read and GPU 1 to Jev.
cd /home/gabriel/Desktop/diffu2 || exit 1
while tmux has-session -t =gpu2 2>/dev/null; do sleep 30; done
tmux new-session -d -s gpu2 "bash runs/htr/pool_v2_resume.sh"
echo "[$(date '+%F %T')] GPU 1: started again after the speed run" >> runs/htr/jev_band.log
tmux new-session -d -s gpu1next "cd /home/gabriel/Desktop/diffu2 && GPU=1 ORDER='a b.rev' bash runs/htr/jev_band.sh"
