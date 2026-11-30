#!/bin/bash
# 30 Nov: a guard against the 27 Nov driver wedge (a headless Chromium's GPU process stuck in the NVIDIA driver: every
# later CUDA job failed and the queue burnt through its runs as "FAILED" for hours). Every minute: does nvidia-smi
# answer within 20 s, and is a browser GPU process of ours holding an NVIDIA GPU? Three unanswered checks in a row:
# the GPU 2 queue (tmux gpu2, poolread) is stopped so nothing more is marked failed, and runs/htr/GPU_WEDGED is written
# with the stuck processes. A browser on an NVIDIA GPU is only logged (it is another session's to close, gracefully).
# Run: tmux new -d -s watchdog "bash runs/htr/gpu_watchdog.sh". Log: runs/htr/gpu_watchdog.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" >> runs/htr/gpu_watchdog.log; }
log "watching"; missed=0; seen=
while sleep 60; do
  if timeout 20 nvidia-smi --query-gpu=index --format=csv,noheader > /dev/null 2>&1; then missed=0; else missed=$((missed + 1)); log "nvidia-smi did not answer ($missed)"; fi
  for pid in $(pgrep -u "$USER" -f -- "--type=gpu-process"); do
    grep -qi nvidia /proc/$pid/maps 2>/dev/null && [ "$seen" != "$pid" ] && { seen=$pid; log "a browser GPU process maps the NVIDIA driver: pid $pid $(tr '\0' ' ' < /proc/$pid/cmdline | cut -c1-160)"; }
  done
  if [ $missed -ge 3 ]; then
    { date; echo "nvidia-smi unanswered 3 times; processes in D state:"; ps -eo pid,user,stat,etime,args | awk '$3 ~ /^D/' | cut -c1-200; } > runs/htr/GPU_WEDGED
    tmux kill-session -t =gpu2 2>/dev/null; tmux kill-session -t =poolread 2>/dev/null
    log "WEDGED: the GPU 2 queue stopped; see runs/htr/GPU_WEDGED. A reboot is needed; resume with runs/htr/after_reboot.sh"; exit 1
  fi
done
