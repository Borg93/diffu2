#!/bin/bash
# 3 Dec, after sglang_image_gpu8.sh. What the eighth check left open: its further denoiser was killed while it drew a
# page, and the page's request was not answered 242 s later; the front, asked to stop afterwards, did not end by
# itself (killed after the 120 s allowed, where an idle front ends in 2 s). SGLang's head answers a page with an error
# once --disagg-timeout seconds have passed since the page arrived (read in its code: disaggregation/orchestrator.py,
# _handle_timeouts); deploy/sglang/disaggregated.yaml now takes that number from PAGE_TIMEOUT_SECONDS. Here, with the
# image diffu-sglang:once and the two manifests' own commands read out of the files, in containers run as their pods:
#
#   T1  PAGE_TIMEOUT_SECONDS=150. A page on the front's denoiser (the bytes of 1 Dec?). Then a page on the further
#       denoiser, which is killed 15 s into it and started again at once, as Kubernetes starts its pod again: what
#       does the page's request get, and how long after it was sent? Do the pages drawn after that come out the same
#       bytes? Then both, idle, asked to stop (SIGTERM): how long, and the exit code.
#   T2  The front asked to stop while its own denoiser draws a page: how long until it has ended, its exit code, and
#       what the page's request gets.
#   T3  One server (server.yaml's arguments) asked to stop while it draws a page: the same three.
#
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu9.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMGO=diffu-sglang:once
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above
API=30087; NET=diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
NS=htr; DOMAIN=$NS.svc.cluster.local
FRONT_DNS=diffu-sglang-front-0.diffu-sglang-front.$DOMAIN; DENOISER_DNS=diffu-sglang-denoiser-0.diffu-sglang-denoiser.$DOMAIN
ALL="diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
TIMEOUT=150
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API$1" 2>/dev/null; }
healthy() { [ "$(code /health)" = 200 ]; }
same() { for k in $(seq 0 $(( $2 - 1 ))); do r=$REF/page_$k.png; [ -f $r ] || r=$O/image2_disagg_pod/page_$k.png; [ -f $r ] || { echo -n "- "; continue; }; [ -f $1/page_$k.png ] || { echo -n "none "; continue; }; cmp -s $1/page_$k.png $r && echo -n "yes " || echo -n "NO "; done; }
seconds() { grep '^{"page' "$1" 2>/dev/null | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"; }
draw() {  # draw KIND PAGES
  rm -rf $O/$1; $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(seconds $O/$1.log); the files drawn on 1 Dec (pages 0 to 3): $(same $O/$1 $2); card $(gpu)"
}
# one_page KIND: one request, for page 0, in the background; its line goes to $O/KIND.log. Sets bench and sent.
one_page() {
  rm -rf $O/$1; : > $O/$1.log
  timeout 900 $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 1 > $O/$1.log 2>&1 & bench=$!
  sent=$(date +%s)
}
# what the request of one_page KIND got: its JSON line, or the client's last words
got() { local line; line=$(grep '^{"page' "$O/$1.log" 2>/dev/null | tail -n 1 | cut -c1-600); [ -n "$line" ] && echo "$line" || echo "no line; the client: $(tail -n 2 "$O/$1.log" | cut -c1-300 | tr '\n' ' ')"; }
# stop_timed CONTAINER ALLOWED: asked to stop as Kubernetes asks a pod (SIGTERM, SIGKILL after ALLOWED seconds)
stop_timed() { local began; began=$(date +%s); docker stop -t "$2" "$1" > /dev/null 2>&1; echo "exit code $(docker inspect -f '{{.State.ExitCode}}' "$1" 2>/dev/null) after $(( $(date +%s) - began )) s (137: killed after the $2 s allowed)"; }
front_started() { logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] started'; }
other_started() { logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] started'; }
one_started() { logs diffu-sglang-one | grep -c 'DenoisingStage\] started'; }
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
finish() {
  kill "$bench" 2>/dev/null; stop_all image9_last
  log "finished (the image's ninth GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
bench=
trap finish EXIT

# ── the manifests' own commands, read out of the files ──────────────────────────────────────────────────────────────
kind=image9
$PY - "$O/$kind" > $O/$kind.extract.log 2>&1 <<'PY'
import re
import sys

import yaml


def documents(name: str) -> tuple[str, list[dict]]:
    raw = open(name, encoding="utf-8").read()
    text = raw.replace("<gpu node label>: <value>", "gpu: value").replace("replicas: <servers>", "replicas: 2")
    text = text.replace("/models/hf-<dit-name>", "MODEL_PATH")
    text = re.sub(r"<[A-Za-z][A-Za-z0-9 .,-]*>", "x", text)  # the placeholders of a site
    return raw, [doc for doc in yaml.safe_load_all(text) if doc]


raw, docs = documents("deploy/sglang/disaggregated.yaml")
for doc in docs:
    if doc["kind"] != "StatefulSet":
        continue
    container = doc["spec"]["template"]["spec"]["containers"][0]
    args = container["args"]
    assert args[:2] == ["/bin/bash", "-c"] and len(args) == 3, args[:2]
    launcher = args[2]
    missing = [line for line in launcher.split("\n") if line.strip() not in raw]
    assert not missing, f"not the file's text: {missing[:3]}"
    open(f"{sys.argv[1]}.{doc['metadata']['name']}.sh", "w", encoding="utf-8").write(launcher)
    values = {entry["name"]: entry.get("value") for entry in container.get("env", [])}
    print(doc["metadata"]["name"], len(launcher.split("\n")), "lines; env", values)
raw, docs = documents("deploy/sglang/server.yaml")
(one,) = [doc for doc in docs if doc["kind"] == "Deployment"]
args = one["spec"]["template"]["spec"]["containers"][0]["args"]
open(f"{sys.argv[1]}.diffu-sglang.args", "w", encoding="utf-8").write("".join(arg + "\0" for arg in args))
print("diffu-sglang", len(args), "arguments:", " ".join(repr(arg) if arg == "" else arg for arg in args))
PY
FRONT_LAUNCHER=$(cat $O/$kind.diffu-sglang-front.sh 2>/dev/null); DENOISER_LAUNCHER=$(cat $O/$kind.diffu-sglang-denoiser.sh 2>/dev/null)
mapfile -d '' -t ONE_ARGS < $O/$kind.diffu-sglang.args 2>/dev/null
ONE_ARGS=("${ONE_ARGS[@]/MODEL_PATH/$M}")
[ -n "$FRONT_LAUNCHER" ] && [ -n "$DENOISER_LAUNCHER" ] && [ "${#ONE_ARGS[@]}" -gt 10 ] || { trap - EXIT; log "$kind FAILED before anything was paused: the manifests' commands were not read: $(tail -n 3 $O/$kind.extract.log | tr '\n' ' ')"; exit 1; }
grep -q 'disagg-timeout "\$PAGE_TIMEOUT_SECONDS"' $O/$kind.diffu-sglang-front.sh || { trap - EXIT; log "$kind FAILED before anything was paused: the front's launcher does not take PAGE_TIMEOUT_SECONDS"; exit 1; }
[ "${DRY:-0}" = 1 ] && { trap - EXIT; cat $O/$kind.extract.log; printf '<%s> ' "${ONE_ARGS[@]}"; echo; exit 0; }

log "ninth image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1
log "$kind: the commands read out of the manifests: $(tr '\n' ' ' < $O/$kind.extract.log | cut -c1-900); card $(gpu)"

front_pod() {  # front_pod EXTRA_DENOISERS
  docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET --network-alias $FRONT_DNS "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:30000 \
      -e EXTRA_DENOISERS=$1 -e PAGE_TIMEOUT_SECONDS=$TIMEOUT -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$FRONT_LAUNCHER" > /dev/null 2>> $LOG
}
denoiser_pod() {
  docker run -d --name diffu-sglang-denoiser-0 --hostname diffu-sglang-denoiser-0 --network $NET --network-alias $DENOISER_DNS "${GPU[@]}" "${POD[@]}" \
      -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$DENOISER_LAUNCHER" > /dev/null 2>> $LOG
}
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | tr '\n' ' '; }
wait_up() {  # wait_up ROLES: the head healthy and that many roles registered
  local began; began=$(date +%s)
  for _ in $(seq 360); do healthy && [ "$(registered | wc -w)" -ge $(( $1 * 2 )) ] && break; running diffu-sglang-front-0 || break; sleep 1; done; sleep 10
  healthy && [ "$(registered | wc -w)" -ge $(( $1 * 2 )) ] || { log "$kind FAILED: not up: registered $(registered); front: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; return 1; }
  log "$kind: up after $(( $(date +%s) - began - 10 )) s: $(registered); the head runs with: $(docker exec diffu-sglang-front-0 bash -c "cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\0' ' ' | grep -o 'disagg-timeout [0-9]*' | head -n 1"); card $(gpu)"
}

# ── T1: a page whose denoiser dies, with the head's timeout at 150 s ────────────────────────────────────────────────
kind=image9_timeout
docker network create $NET > /dev/null 2>> $LOG
front_pod 1; denoiser_pod
if wait_up 4; then
  hit=
  for try in 1 2 3; do
    before=$(other_started); one_page ${kind}_try$try
    while kill -0 $bench 2>/dev/null && [ "$(other_started)" -le "$before" ]; do sleep 1; done
    if [ "$(other_started)" -gt "$before" ]; then hit=$try; break; fi
    wait $bench
    log "$kind: a page the front's denoiser drew: $(got ${kind}_try$try); the file drawn on 1 Dec: $(same $O/${kind}_try$try 1)"
  done
  if [ -n "$hit" ]; then
    sleep 15; docker kill -s KILL diffu-sglang-denoiser-0 > /dev/null 2>&1; killed=$(date +%s)
    docker logs diffu-sglang-denoiser-0 > $O/$kind.diffu-sglang-denoiser-0.killed.log 2>&1; docker rm -f diffu-sglang-denoiser-0 > /dev/null 2>&1
    regs() { logs diffu-sglang-front-0 | grep -c 'registered RoleType\.DENOISER\[1\]'; }
    before=$(regs); denoiser_pod
    for _ in $(seq 240); do [ "$(regs)" -gt "$before" ] && break; running diffu-sglang-denoiser-0 || break; sleep 1; done
    log "$kind: the further denoiser killed $(( killed - sent )) s after its page was sent and started again at once: registrations of DENOISER[1] at the head $before before, $(regs) $(( $(date +%s) - killed )) s after the kill; the front kept running: $(running diffu-sglang-front-0 && echo yes || echo NO)"
    for _ in $(seq 400); do kill -0 $bench 2>/dev/null || break; sleep 1; done
    if kill -0 $bench 2>/dev/null; then
      log "$kind: the page's request is NOT answered $(( $(date +%s) - sent )) s after it was sent (PAGE_TIMEOUT_SECONDS=$TIMEOUT)"; kill $bench 2>/dev/null
    else
      log "$kind: the page's request got: $(got ${kind}_try$hit); the head said: $(logs diffu-sglang-front-0 | grep '^\[head\]' | grep -i 'timeout\|not completed\| 500 \| 504 ' | tail -n 3 | cut -c1-300 | tr '\n' ' ')"
    fi
    front_before=$(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished')
    draw ${kind}_after 2
    log "$kind: pages finished since by the front's denoiser $(( $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished') - front_before )), by the one started again $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished')"
  else
    log "$kind: left out: the further denoiser was handed no page in three"
  fi
  log "$kind: both idle and asked to stop: the denoiser: $(stop_timed diffu-sglang-denoiser-0 120); the front: $(stop_timed diffu-sglang-front-0 120); the front's last words: $(logs diffu-sglang-front-0 | grep '^\[front\]' | tail -n 1)"
fi
stop_all $kind

# ── T2: the front asked to stop while its own denoiser draws ────────────────────────────────────────────────────────
kind=image9_stop_front
docker network create $NET > /dev/null 2>> $LOG
front_pod 0
if wait_up 3; then
  before=$(front_started); one_page $kind
  for _ in $(seq 180); do [ "$(front_started)" -gt "$before" ] && break; kill -0 $bench 2>/dev/null || break; sleep 1; done
  if [ "$(front_started)" -gt "$before" ]; then
    sleep 20; stopped="$(stop_timed diffu-sglang-front-0 120)"
    for _ in $(seq 30); do kill -0 $bench 2>/dev/null || break; sleep 1; done
    log "$kind: asked to stop 20 s into a page (sent $(( $(date +%s) - sent )) s ago): $stopped; the page's request got: $(got $kind); its words: $(logs diffu-sglang-front-0 | grep '^\[front\]\|Waiting for\|Shutting down' | tail -n 3 | cut -c1-200 | tr '\n' ' ')"
  else
    log "$kind: left out: no page started: $(got $kind)"
  fi
  kill $bench 2>/dev/null
fi
stop_all $kind

# ── T3: one server (server.yaml's arguments) asked to stop while it draws ───────────────────────────────────────────
kind=image9_stop_single
docker run -d --name diffu-sglang-one "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:30000 $IMGO "${ONE_ARGS[@]}" > /dev/null 2>> $LOG
for _ in $(seq 120); do healthy && break; running diffu-sglang-one || break; sleep 5; done
if healthy; then
  before=$(one_started); one_page $kind
  for _ in $(seq 180); do [ "$(one_started)" -gt "$before" ] && break; kill -0 $bench 2>/dev/null || break; sleep 1; done
  if [ "$(one_started)" -gt "$before" ]; then
    sleep 20; stopped="$(stop_timed diffu-sglang-one 150)"
    for _ in $(seq 30); do kill -0 $bench 2>/dev/null || break; sleep 1; done
    log "$kind: server.yaml's arguments; asked to stop 20 s into a page (sent $(( $(date +%s) - sent )) s ago): $stopped; the page's request got: $(got $kind); the file drawn on 1 Dec: $(same $O/$kind 1); its last words: $(logs diffu-sglang-one | grep -v 'it/s\]\|s/it\]' | tail -n 3 | cut -c1-200 | tr '\n' ' ')"
  else
    log "$kind: left out: no page started: $(got $kind)"
  fi
  kill $bench 2>/dev/null
else
  log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 6 | cut -c1-500 | tr '\n' ' ')"
fi
stop_all $kind
