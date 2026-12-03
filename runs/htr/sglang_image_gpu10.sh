#!/bin/bash
# 3 Dec, after sglang_image_gpu9.sh. diffu-run's client of the server (packages/runner, sglang.py) gave a page up
# the moment the server could not be reached: while a front started again (35 s here, longer on a cluster) each
# actor would have written every page it was handed as a failed row. It now waits for a server that is away and
# sends the page again (for up to 15 minutes). Here, the case it is for, with the image diffu-sglang:once and
# deploy/sglang/disaggregated.yaml's own launchers in containers run as its pods:
#
#   R1  a front and one further denoiser; diffu-run (Ray Data), two actors, 4 pages. Twenty seconds after both
#       denoisers have begun a page, the front is stopped as Kubernetes stops a pod (SIGTERM, SIGKILL after the
#       manifest's 30 s) and started again; the further denoiser is left alone (it is in the middle of a page for a
#       head that is gone). A container that ends by itself is started again, as the kubelet does. Does the run
#       end with 4 pages and none failed, the pages the bytes of 1 Dec? How long was the server away for an actor?
#
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu10.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMGO=diffu-sglang:once
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; MM=$MODELS/moss-diffu-moss-above
API=30087; NET=diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
NS=htr; DOMAIN=$NS.svc.cluster.local
FRONT_DNS=diffu-sglang-front-0.diffu-sglang-front.$DOMAIN; DENOISER_DNS=diffu-sglang-denoiser-0.diffu-sglang-denoiser.$DOMAIN
ALL="diffu-sglang-front-0 diffu-sglang-denoiser-0"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
PAGES=4; GRACE=30
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API$1" 2>/dev/null; }
healthy() { [ "$(code /health)" = 200 ]; }
front_started() { logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] started'; }
other_started() { logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] started'; }
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
run=; kubelet_pid=
finish() {
  [ -n "$kubelet_pid" ] && kill "$kubelet_pid" 2>/dev/null
  [ -n "$run" ] && kill "$run" 2>/dev/null
  stop_all image10_last
  log "finished (the image's tenth GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

# ── the manifest's own launchers and its page timeout, read out of the file ─────────────────────────────────────────
kind=image10
$PY - "$O/$kind" > $O/$kind.extract.log 2>&1 <<'PY'
import re
import sys

import yaml

raw = open("deploy/sglang/disaggregated.yaml", encoding="utf-8").read()
text = raw.replace("<gpu node label>: <value>", "gpu: value").replace("/models/hf-<dit-name>", "MODEL_PATH")
text = re.sub(r"<[A-Za-z][A-Za-z0-9 .,-]*>", "x", text)  # the placeholders of a site
for doc in yaml.safe_load_all(text):
    if not doc or doc["kind"] != "StatefulSet":
        continue
    spec = doc["spec"]["template"]["spec"]
    container = spec["containers"][0]
    args = container["args"]
    assert args[:2] == ["/bin/bash", "-c"] and len(args) == 3, args[:2]
    launcher = args[2]
    missing = [line for line in launcher.split("\n") if line.strip() not in raw]
    assert not missing, f"not the file's text: {missing[:3]}"
    name = doc["metadata"]["name"]
    open(f"{sys.argv[1]}.{name}.sh", "w", encoding="utf-8").write(launcher)
    values = {entry["name"]: entry.get("value") for entry in container.get("env", [])}
    if "PAGE_TIMEOUT_SECONDS" in values:
        open(f"{sys.argv[1]}.page_timeout", "w", encoding="utf-8").write(values["PAGE_TIMEOUT_SECONDS"])
    print(name, len(launcher.split("\n")), "lines; env", values, "; grace", spec["terminationGracePeriodSeconds"], "s")
PY
FRONT_LAUNCHER=$(cat $O/$kind.diffu-sglang-front.sh 2>/dev/null); DENOISER_LAUNCHER=$(cat $O/$kind.diffu-sglang-denoiser.sh 2>/dev/null)
TIMEOUT=$(cat $O/$kind.page_timeout 2>/dev/null)
[ -n "$FRONT_LAUNCHER" ] && [ -n "$DENOISER_LAUNCHER" ] && [ -n "$TIMEOUT" ] || { trap - EXIT; log "$kind FAILED before anything was paused: the manifest's launchers were not read: $(tail -n 3 $O/$kind.extract.log | tr '\n' ' ')"; exit 1; }
[ "${DRY:-0}" = 1 ] && { trap - EXIT; cat $O/$kind.extract.log; echo "page timeout $TIMEOUT"; exit 0; }

log "tenth image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL diffu-sglang-one; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1
log "$kind: the launchers read out of deploy/sglang/disaggregated.yaml: $(tr '\n' ' ' < $O/$kind.extract.log | cut -c1-700); card $(gpu)"

front_pod() {
  docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET --network-alias $FRONT_DNS "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:30000 \
      -e EXTRA_DENOISERS=1 -e PAGE_TIMEOUT_SECONDS=$TIMEOUT -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$FRONT_LAUNCHER" > /dev/null 2>> $LOG
}
denoiser_pod() {
  docker run -d --name diffu-sglang-denoiser-0 --hostname diffu-sglang-denoiser-0 --network $NET --network-alias $DENOISER_DNS "${GPU[@]}" "${POD[@]}" \
      -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$DENOISER_LAUNCHER" > /dev/null 2>> $LOG
}
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | tr '\n' ' '; }
wait_up() {  # wait_up ROLES: the head healthy and that many roles registered
  local began; began=$(date +%s)
  for _ in $(seq 360); do healthy && [ "$(registered | wc -w)" -ge $(( $1 * 2 )) ] && break; running diffu-sglang-front-0 || break; sleep 1; done
  healthy && [ "$(registered | wc -w)" -ge $(( $1 * 2 )) ] || { log "$kind FAILED: not up: registered $(registered); front: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; return 1; }
  log "$kind: up after $(( $(date +%s) - began )) s: $(registered); card $(gpu)"
}
# as the kubelet: a pod's container that has ended by itself is started again
kubelet() {
  while :; do
    for c in $ALL; do
      docker inspect "$c" > /dev/null 2>&1 || continue
      running "$c" && continue
      log "$kind: $c ended by itself with exit code $(docker inspect -f '{{.State.ExitCode}}' "$c" 2>/dev/null): started again, as the kubelet does; its last words: $(logs "$c" | grep -v 'it/s\]\|s/it\]' | tail -n 2 | cut -c1-240 | tr '\n' ' ')"
      docker logs "$c" > "$O/$kind.$c.ended-$(date +%H%M%S).log" 2>&1; docker rm -f "$c" > /dev/null 2>&1
      if [ "$c" = diffu-sglang-front-0 ]; then front_pod; else denoiser_pod; fi
    done
    sleep 5
  done
}

# ── R1: the front started again in the middle of a run ──────────────────────────────────────────────────────────────
kind=image10_restart
docker network create $NET > /dev/null 2>> $LOG
front_pod; denoiser_pod
wait_up 4 || exit 1
RAY=$O/image10_ray; rm -rf $RAY; mkdir -p $RAY; head -n $PAGES $B/set40/jobs.jsonl > $RAY/run.jsonl
echo '{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}' > $RAY/draw.json
log "$kind: diffu-run, $PAGES pages, two actors; card $(gpu)"
began=$(date +%s)
# RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: under `uv run` Ray would package the working directory, which holds data/htr
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout 3000 uv run diffu-run --jobs $RAY/run.jsonl --out $RAY/out \
    --model $MM --draw-settings $RAY/draw.json --gpus 1 --actors-per-gpu 2 --sglang-url http://127.0.0.1:$API > $RAY/run.log 2>&1 & run=$!
for _ in $(seq 400); do [ "$(front_started)" -ge 1 ] && [ "$(other_started)" -ge 1 ] && break; kill -0 $run 2>/dev/null || break; sleep 1; done
if [ "$(front_started)" -ge 1 ] && [ "$(other_started)" -ge 1 ]; then
  sleep 20
  docker logs diffu-sglang-front-0 > $O/$kind.diffu-sglang-front-0.first.log 2>&1
  down=$(date +%s); docker stop -t $GRACE diffu-sglang-front-0 > /dev/null 2>&1
  log "$kind: the front asked to stop $(( down - began )) s into the run, a page begun on each denoiser: exit code $(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-front-0 2>/dev/null) after $(( $(date +%s) - down )) s (137: killed after the $GRACE s allowed); the further denoiser still runs: $(running diffu-sglang-denoiser-0 && echo yes || echo NO)"
  docker logs diffu-sglang-front-0 > $O/$kind.diffu-sglang-front-0.stopped.log 2>&1; docker rm -f diffu-sglang-front-0 > /dev/null 2>&1
  front_pod
  wait_up 3 && log "$kind: the front back $(( $(date +%s) - down )) s after it was asked to stop; the further denoiser still runs: $(running diffu-sglang-denoiser-0 && echo yes || echo NO)"
  kubelet & kubelet_pid=$!
else
  log "$kind: the front was not stopped: no page begun on both denoisers (front $(front_started), other $(other_started))"
fi
wait $run; status=$?; run=
[ -n "$kubelet_pid" ] && { kill "$kubelet_pid" 2>/dev/null; kubelet_pid=; }
[ $status = 0 ] && log "$kind: diffu-run ended in $(( $(date +%s) - began )) s; card $(gpu)" || log "$kind: diffu-run FAILED with $status: $(grep -v '^ *$' $RAY/run.log | tail -n 8 | cut -c1-600 | tr '\n' ' ')"
log "$kind: the run's actors said the server could not be reached $(clean < $RAY/run.log | grep -c 'cannot be reached') time(s), that it answers again $(clean < $RAY/run.log | grep -c 'answers again') time(s): $(clean < $RAY/run.log | grep -o 'answers again, [0-9]* s' | tr '\n' ';')"
log "$kind: pages finished by the front's denoiser $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished') since it is back ($(clean < $O/$kind.diffu-sglang-front-0.stopped.log | grep -c '^\[denoiser\].*DenoisingStage\] finished') before), by the other $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished') in all; the table: $(CUDA_VISIBLE_DEVICES= RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -I - <<PY 2>&1 | tail -n 9 | tr '\n' ';'
import json
import lance
O = "$O"
rows = {row["id"]: row for row in lance.dataset("$RAY/out/pages.lance").scanner(blob_handling="all_binary").to_table().to_pylist()}
ids = [json.loads(line)["id"] for line in open("$RAY/run.jsonl", encoding="utf-8").read().split("\n") if line]
print(len(rows), "rows,", sum(bool(row.get("error")) for row in rows.values()), "failed")
for k, page in enumerate(ids):
    row = rows.get(page)
    if row is None or row.get("error"):
        print(k, "no page:", None if row is None else row["error"][:300]); continue
    same = row["image"] == open(f"{O}/sglang40_ray_bf16_sage_eager/page_{k}.jpg", "rb").read()
    print(f"page {k}: {row['seconds']:.1f} s; the bytes the host's run stored on 1 Dec: {same}")
PY
)"
log "$kind: errors in the logs: front $(logs diffu-sglang-front-0 | grep -c -i 'traceback\|out of memory'), other $(logs diffu-sglang-denoiser-0 | grep -c -i 'traceback\|out of memory'), run $(grep -c -i 'traceback\|out of memory' $RAY/run.log); the further denoiser's words about the head that went: $(logs diffu-sglang-denoiser-0 | grep -i 'error\|fail\|timeout\|unreach\|refus' | grep -v 'it/s\]' | tail -n 3 | cut -c1-240 | tr '\n' ' ')"
stop_all $kind
