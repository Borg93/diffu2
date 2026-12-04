#!/bin/bash
# 3 Dec: GPUs 0 and 1 are ours only until 4 Dec 09:00 (Gabriel, 3 Dec 22:10). At AT (08:40) whatever of OURS still
# runs on them is stopped, so they are free at 09:00 whoever is at the keyboard: the sessions that start jobs there
# first (night, twogpu, gpu0, gpu1), then the SGLang containers, then our own processes that compute on the two cards
# (SIGTERM, SIGKILL after a minute). Another user's process is never touched. GPU 2 and its sessions are left alone.
# A training stopped so goes on later from its last checkpoint (rl_control.sh: its STATE file).
#   tmux new -d -s release "bash runs/htr/release_gpus.sh"        Log: runs/htr/release_gpus.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/htr/release_gpus.log; }
AT=${AT:-2026-12-04 08:40}
ours() {  # our own compute processes on GPUs 0 and 1
  local uuids; uuids=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0,1 | tr '\n' '|' | sed 's/|$//')
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -E "$uuids" | awk -F', ' '{print $2}' | while read -r pid; do
    [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = "$USER" ] && echo "$pid"
  done
}
log "GPUs 0 and 1 are given back at $AT; waiting"
while [ "$(date +%s)" -lt "$(date -d "$AT" +%s)" ]; do sleep 60; done
log "giving GPUs 0 and 1 back: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 0,1 | tr '\n' ';'); our processes there: $(ours | tr '\n' ' ')"
for s in night twogpu gpu0 gpu1; do tmux has-session -t "=$s" 2>/dev/null && { log "session $s was alive: closed"; tmux kill-session -t "=$s"; }; done
for c in diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0 diffu-sglang-denoiser-1; do docker inspect "$c" > /dev/null 2>&1 && { docker rm -f "$c" > /dev/null 2>&1; log "container $c removed"; }; done
sleep 20
pids=$(ours); [ -n "$pids" ] && { log "asking to stop: $(for p in $pids; do ps -o pid=,etime=,cmd= -p "$p" | cut -c1-120; done | tr '\n' ';')"; kill $pids 2>/dev/null; sleep 60; }
pids=$(ours); [ -n "$pids" ] && { log "still there after a minute, killed: $pids"; kill -9 $pids 2>/dev/null; sleep 10; }
log "GPUs 0 and 1 now: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 0,1 | tr '\n' ';'); our processes there: $(ours | wc -l)"
