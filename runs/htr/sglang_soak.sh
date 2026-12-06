#!/bin/bash
# 5 Dec: the generator's soak run (CURATION E84; Gabriel 5 Dec: "why not do the soak test on both gpus ... so we know
# throughput for 2 gpus"). Until now the longest run through SGLang was 40 pages. This draws 500 new pages (250
# openings of 250 volumes, soak500, built as set40 was) through diffu-run (Ray Data, two actors) against
# deploy/sglang/disaggregated.yaml's own launchers: the front on GPU 2, one further denoiser on GPU 1; the run file
# read from and the page table written to an object store (the local MinIO of E83). About 4.5 hours at 114 pages an hour.
# What it answers: do two cards keep 63 s a page for hours; does anything grow (GPU memory, the containers', the
# driver's); how many pages fail; what the table and the store look like after 500 pages.
#
# GPU 1 is not ours: Jev runs there while its owner is away (tmux gpu1next, jev_band.sh). This stops Jev first (it
# loses the scans of an unwritten part, 5,000 at most, and goes on where it was), and starts it again at its end.
# Every 20 s it looks for a process of another user on GPU 1 and, when one is there, stops everything at once (exit 3;
# the run is resumable: the same command draws the pages the table lacks).
# In GPU 2's queue: before_filler.sh calls it before the full-size RL run. It never blocks the queue: every wait ends.
#   bash runs/htr/sglang_soak.sh        Log: runs/htr/sglang_soak.log; files: /mnt/scratch/gabriel/moss_bench/soak500/out
# Environment: PAGES (500), ACTORS (2), NAME (the run's name in the store; a name that holds a table is resumed),
# MARK (the file that says the run ran to its end: a short trial names another, so the real run is not skipped).
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/sglang_soak.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMGO=diffu-sglang:once
B=/mnt/scratch/gabriel/moss_bench; S=$B/soak500; O=$S/out
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; MM=$MODELS/moss-diffu-moss-above
API=30087; NET=diffu-sglang-soak
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
NS=htr; DOMAIN=$NS.svc.cluster.local
FRONT_DNS=diffu-sglang-front-0.diffu-sglang-front.$DOMAIN; DENOISER_DNS=diffu-sglang-denoiser-0.diffu-sglang-denoiser.$DOMAIN
ALL="diffu-sglang-front-0 diffu-sglang-denoiser-0"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
PAGES=${PAGES:-500}; ACTORS=${ACTORS:-2}; NAME=${NAME:-soak_$(date +%m%d_%H%M)}
STORE=s3://diffu-test/soak/$NAME; MARK=${MARK:-$S/DONE}
# the local MinIO's throwaway settings (E83); nothing of a real store
export AWS_ACCESS_KEY_ID=difftest AWS_SECRET_ACCESS_KEY=difftest-local-only AWS_ENDPOINT_URL=http://127.0.0.1:9100 AWS_ALLOW_HTTP=true AWS_REGION=us-east-1 AWS_EC2_METADATA_DISABLED=true

[ -e $MARK ] && { log "the soak run ran to its end before ($(cat $MARK)): nothing to do"; exit 0; }
[ -s $S/jobs.jsonl ] || { log "no run file ($S/jobs.jsonl): not started"; exit 1; }
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:9100/minio/health/live)" = 200 ] || { log "the store (MinIO on 9100) does not answer: not started"; exit 1; }
mkdir -p $O

uuid1=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 1)
ours() {  # is process $1 inside one of this run's containers? They run as the image's user (10001), not as us
  local id
  for c in $ALL; do
    id=$(docker inspect -f '{{.Id}}' "$c" 2>/dev/null) || continue
    grep -q "$id" "/proc/$1/cgroup" 2>/dev/null && return 0
  done
  return 1
}
others() {  # processes on GPU 1 that are neither ours nor of this run's containers (5 Dec: the denoiser's own
  # process, user 10001, was taken for another user's and the run stopped itself before its first page)
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid1" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')  # empty: a process of ours that ended since the listing
    [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || ours "$pid" || echo "$pid"
  done
}
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1"; }
gpu() { nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 1,2 | tr '\n' ';'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
healthy() { [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API/health" 2>/dev/null)" = 200 ]; }
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$NAME.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
jev_was=0
stop_jev() {  # Jev on GPU 1 (jev_band.sh in tmux gpu1next): its loop first, then its scorer's process group
  tmux has-session -t =gpu1next 2>/dev/null && tmux kill-session -t =gpu1next
  local pids; pids=$(pgrep -f "diffu_htr_train.jev.score .*jev_band/band" | tr '\n' ' ')
  [ -n "$pids" ] || return 0
  jev_was=1; log "stopping Jev on GPU 1 (processes $pids): $(cat runs/htr/curate/jev/scores/part-*.jsonl | wc -l) scans scored"
  for pid in $pids; do kill -TERM -- "-$(ps -o pgid= -p "$pid" | tr -d ' ')" 2>/dev/null; done
  for _ in $(seq 30); do [ -z "$(pgrep -f 'diffu_htr_train.jev.score .*jev_band/band')" ] && break; sleep 2; done
  for pid in $(pgrep -f "diffu_htr_train.jev.score .*jev_band/band"); do kill -KILL -- "-$(ps -o pgid= -p "$pid" | tr -d ' ')" 2>/dev/null; done
  sleep 10
}
start_jev() {  # as it was started on 4 Dec; it waits by itself when the card is taken
  [ -n "$(others)" ] && { log "GPU 1 is its owner's again: Jev is not started"; return; }
  tmux has-session -t =gpu1next 2>/dev/null || tmux new-session -d -s gpu1next "GPU=1 ORDER='a b.rev' bash runs/htr/jev_band.sh"
  log "Jev started again on GPU 1 (tmux gpu1next)"
}
run=; sampler=; watcher=
finish() {
  [ -n "$sampler" ] && kill "$sampler" 2>/dev/null
  [ -n "$watcher" ] && kill "$watcher" 2>/dev/null
  [ -n "$run" ] && kill -TERM -- "-$run" 2>/dev/null
  stop_all
  log "finished (the soak run); cards $(gpu)"
  start_jev
}

[ -n "$(others)" ] && { log "another user's process is on GPU 1: not started"; exit 3; }
for _ in $(seq 120); do [ "$(used 2)" -lt 2000 ] && break; sleep 10; done
[ "$(used 2)" -lt 2000 ] || { log "GPU 2 is not free after 20 minutes ($(used 2) MiB): not started"; exit 1; }
trap finish EXIT
stop_jev
for _ in $(seq 30); do [ "$(used 1)" -lt 2000 ] && break; sleep 10; done
[ "$(used 1)" -lt 2000 ] || { log "GPU 1 is not free ($(used 1) MiB): not started"; exit 1; }
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1
log "the soak run $NAME: $PAGES pages, $ACTORS actors, the front on GPU 2 and a further denoiser on GPU 1, the store $STORE; cards $(gpu)"

# the manifest's own launchers, as sglang_two_gpu.sh reads them
$PY - "$O/$NAME" > $O/$NAME.extract.log 2>&1 <<'PY'
import re
import sys

import yaml

raw = open("deploy/sglang/disaggregated.yaml", encoding="utf-8").read()
text = raw.replace("<gpu node label>: <value>", "gpu: value").replace("/models/hf-<dit-name>", "MODEL_PATH")
text = re.sub(r"<[A-Za-z][A-Za-z0-9 .,-]*>", "x", text)  # the placeholders of a site
for doc in yaml.safe_load_all(text):
    if not doc or doc["kind"] != "StatefulSet":
        continue
    container = doc["spec"]["template"]["spec"]["containers"][0]
    args = container["args"]
    assert args[:2] == ["/bin/bash", "-c"] and len(args) == 3, args[:2]
    name = doc["metadata"]["name"]
    open(f"{sys.argv[1]}.{name}.sh", "w", encoding="utf-8").write(args[2])
    values = {entry["name"]: entry.get("value") for entry in container.get("env", [])}
    if "PAGE_TIMEOUT_SECONDS" in values:
        open(f"{sys.argv[1]}.page_timeout", "w", encoding="utf-8").write(values["PAGE_TIMEOUT_SECONDS"])
    print(name, len(args[2].split("\n")), "lines")
PY
FRONT_LAUNCHER=$(cat $O/$NAME.diffu-sglang-front.sh 2>/dev/null); DENOISER_LAUNCHER=$(cat $O/$NAME.diffu-sglang-denoiser.sh 2>/dev/null)
TIMEOUT=$(cat $O/$NAME.page_timeout 2>/dev/null)
[ -n "$FRONT_LAUNCHER" ] && [ -n "$DENOISER_LAUNCHER" ] && [ -n "$TIMEOUT" ] || { log "FAILED: the manifest's launchers were not read: $(tail -n 3 $O/$NAME.extract.log | tr '\n' ' ')"; exit 1; }

docker network create $NET > /dev/null 2>> $LOG
docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET --network-alias $FRONT_DNS --gpus device=2 "${POD[@]}" -p 127.0.0.1:$API:30000 \
    -e EXTRA_DENOISERS=1 -e PAGE_TIMEOUT_SECONDS=$TIMEOUT -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$FRONT_LAUNCHER" > /dev/null 2>> $LOG
docker run -d --name diffu-sglang-denoiser-0 --hostname diffu-sglang-denoiser-0 --network $NET --network-alias $DENOISER_DNS --gpus device=1 "${POD[@]}" \
    -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$DENOISER_LAUNCHER" > /dev/null 2>> $LOG
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | tr '\n' ' '; }
began=$(date +%s); for _ in $(seq 600); do healthy && [ "$(registered | wc -w)" -ge 8 ] && break; running diffu-sglang-front-0 || break; [ -n "$(others)" ] && break; sleep 1; done
[ -n "$(others)" ] && { log "another user's process is on GPU 1: stopping before the first page"; exit 3; }
healthy && [ "$(registered | wc -w)" -ge 8 ] || { log "FAILED: not up: registered $(registered); front: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' '); other: $(logs diffu-sglang-denoiser-0 | grep -v 'it/s\]' | tail -n 4 | cut -c1-400 | tr '\n' ' ')"; exit 1; }
log "up after $(( $(date +%s) - began )) s: $(registered); cards $(gpu)"

# the run file into the store, the draw settings beside the logs
head -n "$PAGES" $S/jobs.jsonl > "$O/$NAME.run.jsonl"
echo '{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}' > "$O/$NAME.draw.json"
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --package diffu-runner python - "$O/$NAME.run.jsonl" "$STORE/run.jsonl" >> $LOG 2>&1 <<'PY' || { log "FAILED: the run file was not put into the store"; exit 1; }
import sys
from pathlib import Path

from diffu_runner.place import write_text

write_text(sys.argv[2], Path(sys.argv[1]).read_text(encoding="utf-8"))
PY

# what is watched while it runs: the cards every 30 s; every 5 minutes the containers' and the run's memory
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -i 1,2 -l 30 > "$O/$NAME.gpu.csv" & sampler=$!
(
  while sleep 300; do
    now=$(date '+%F %T')
    docker stats --no-stream --format "$now,{{.Name}},{{.MemUsage}}" $ALL 2>/dev/null
    echo "$now,diffu-run,$(ps -u $(id -u) -o rss=,cmd= | grep -a 'diffu-run\|ray::\|raylet\|gcs_server' | grep -v grep | awk '{s+=$1} END {printf "%.1fGiB", s/1048576}')"
  done > "$O/$NAME.memory.csv" 2>/dev/null
) & watcher=$!

began=$(date +%s)
# the actors' read-back on GPU 1: the front's card held 92 of 96 GiB with two actors on it (3 Dec)
# RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: under `uv run` Ray would package the working directory, which holds data/htr
setsid bash -c "CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout 25200 uv run diffu-run --jobs $STORE/run.jsonl --out $STORE/out \
    --model $MM --draw-settings $O/$NAME.draw.json --gpus 1 --actors-per-gpu $ACTORS --sglang-url http://127.0.0.1:$API > $O/$NAME.run.log 2>&1" & run=$!
gave=0
while kill -0 $run 2>/dev/null; do
  if [ -n "$(others)" ]; then gave=1; log "another user's process is on GPU 1: stopping the run (resumable: NAME=$NAME)"; kill -TERM -- "-$run" 2>/dev/null; sleep 20; kill -KILL -- "-$run" 2>/dev/null; break; fi
  sleep 20
done
wait $run 2>/dev/null; status=$?; run=
kill "$sampler" "$watcher" 2>/dev/null; sampler=; watcher=
took=$(( $(date +%s) - began ))
[ $status = 0 ] && log "diffu-run ended in $took s; cards $(gpu)" || log "diffu-run ended with $status after $took s: $(grep -v '^ *$' "$O/$NAME.run.log" | tail -n 8 | cut -c1-600 | tr '\n' ' ')"
log "pages finished by the front's denoiser (GPU 2) $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'), by the further denoiser (GPU 1) $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished'); errors in the logs: front $(logs diffu-sglang-front-0 | grep -c -i 'traceback\|out of memory'), other $(logs diffu-sglang-denoiser-0 | grep -c -i 'traceback\|out of memory')"
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --package diffu-runner python runs/htr/sglang_soak_report.py "$STORE/out" "$O/$NAME" "$took" 2>&1 | grep -v "WARN\|^ *$" | while IFS= read -r line; do log "$line"; done
[ $gave = 1 ] && exit 3
[ $status = 0 ] && echo "$NAME $(date '+%F %T')" > $MARK
exit 0
