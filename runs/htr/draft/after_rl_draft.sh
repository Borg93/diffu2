#!/bin/bash
# 8 Dec: when the draft run (tmux gpu2train) ends, GPU 2 goes back to pool_v2's read.
cd /home/gabriel/Desktop/diffu2 || exit 1
while tmux has-session -t =gpu2 2>/dev/null; do sleep 30; done
tmux new-session -d -s gpu2 "bash runs/htr/pool_v2_resume.sh"
