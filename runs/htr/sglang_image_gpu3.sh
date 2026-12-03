#!/bin/bash
# 3 Dec, after sglang_image_gpu2.sh: the disaggregated layout deploy/sglang/disaggregated.yaml is rewritten to, run
# in containers. The "front": the head, the encoder, the decoder and the first denoiser as FOUR PROCESSES OF ONE
# CONTAINER on one GPU, which is the all-on-one-GPU layout measured on 1 Dec. The head and the encoder then share a
# filesystem (the head hands the encoder the sample page as a file's path), and no GPU is spent on an encoder or a
# decoder alone (17 GB and 2 GB, about 1 % of a page each; Kubernetes gives a container whole GPUs, and two
# containers of a pod never the same one). Every further denoiser is a container of its own, told its own name.
#   E4  the front (FRONT_SCRIPT below, the manifest's own launcher) and one further denoiser, started at once:
#       4 pages (two a denoiser) against the 1 Dec files. Then one process of the front killed: does the container
#       end, so that it is started whole again? Then the front started again beside the denoiser that kept running:
#       does that denoiser join the new head? Then the front stopped as Kubernetes stops a pod (SIGTERM): does
#       every process end by itself, and in how long?
# Before it, the container's speed. One server in a container draws at 2.18 and 2.22 s a step where the host's
# server draws at 2.09 and 2.11 s, from the same card temperature, the pages the same bytes (sglang_image_gpu2.sh;
# Docker's system-call filter is not it: 2.18 and 2.23 s with it off). Two runs of 3 pages to find what is:
#   D4  the container as before, with this session's CPU re-read stopped for its length (SIGSTOP, then SIGCONT: 24
#       threads at nice 15). A container is another scheduling group than the user's own processes, so on a busy
#       machine its GPU-feeding thread shares a core with them at equal weight, which a process of the user's at
#       nice 0 does not. If that is it, it is this workstation's load, not the image.
#   D5  the container without the pod's hardening (not read-only, capabilities kept, privileges may be gained).
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu3.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMG=diffu-sglang:dev; B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; API=30087; NET=diffu-sglang-check
PY=/mnt/scratch/gabriel/envs/guide_check/bin/python
ALL="diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0"
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
same() { for k in $(seq 0 $(( $2 - 1 ))); do cmp -s $1/page_$k.png $REF/page_$k.png && echo -n "yes " || echo -n "NO "; done; }
draw() {  # draw KIND PAGES
  $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(grep '^{"page' $O/$1.log | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"); the files drawn on 1 Dec: $(same $O/$1 $2); card $(gpu)"
}
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
finish() {
  pkill -CONT -u "$USER" -f reread_cpu.py 2>/dev/null
  stop_all image3_last
  log "finished (the image's third GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

# The front's launcher, the text deploy/sglang/disaggregated.yaml gives bash (there with the pod's DNS names): the
# encoder, the decoder, denoiser 0 and the head as four processes, each line of their logs marked with the role;
# SIGTERM passed on to the four; and the container ends, not zero, as soon as one of them ends, so that it is started
# whole again. The head's list of denoisers: the front's own first, then the others (EXTRA_DENOISER_URLS).
read -r -d '' FRONT_SCRIPT <<'EOF'
pids=(); stopping=0
role() {  # role NAME ARGUMENT ...: one sglang process in the background, its log lines marked with NAME
  local name=$1; shift
  sglang serve $COMMON "$@" --log-level info > >(sed -u "s/^/[$name] /") 2>&1 &
  pids+=($!)
}
trap 'stopping=1; kill -TERM "${pids[@]}" 2>/dev/null' TERM INT
role encoder --disagg-role encoder --disagg-instance-id 0 --disagg-server-addr "tcp://$SELF:31000" \
    --disagg-p2p-hostname "$SELF" --scheduler-port 31110 --master-port 31510 --num-gpus 1 --base-gpu-id 0
role decoder --disagg-role decoder --disagg-instance-id 0 --disagg-server-addr "tcp://$SELF:31000" \
    --disagg-p2p-hostname "$SELF" --scheduler-port 31130 --master-port 31530 --num-gpus 1 --base-gpu-id 0
role denoiser --disagg-role denoiser --disagg-instance-id 0 --disagg-server-addr "tcp://$SELF:31000" \
    --disagg-p2p-hostname "$SELF" --scheduler-port 31120 --master-port 31520 --num-gpus 1 --base-gpu-id 0
role head --disagg-role server --scheduler-port 31000 --host 0.0.0.0 --port "$PORT" --output-path "" --input-save-path "" \
    --encoder-urls "tcp://$SELF:31110" --denoiser-urls "tcp://$SELF:31120${EXTRA_DENOISER_URLS:+;$EXTRA_DENOISER_URLS}" \
    --decoder-urls "tcp://$SELF:31130" --disagg-timeout 1200
wait -n "${pids[@]}"; code=$?
if [ $stopping = 1 ]; then echo "[front] asked to stop: the four were sent SIGTERM"  # once: a second one may cut a clean stop short
else echo "[front] a process ended by itself (status $code): stopping the others"; kill -TERM "${pids[@]}" 2>/dev/null; fi
wait "${pids[@]}" 2>/dev/null
[ $stopping = 1 ] && exit 0 || exit 1
EOF

docker image inspect $IMG > /dev/null 2>&1 || { log "third image check left out: no $IMG"; exit 1; }
log "third image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1

# one server in a container: one KIND, then the docker options in place of the pod's (POD) when any is given
one() {
  local kind=$1; shift; local options=("${POD[@]}"); [ $# -gt 0 ] && options=("$@")
  log "$kind: sglang serve in a container; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
  docker run -d --name diffu-sglang-one "${GPU[@]}" "${options[@]}" -p 127.0.0.1:$API:$API $IMG \
      sglang serve $COMMON --num-gpus 1 --host 0.0.0.0 --port $API --output-path "" --input-save-path "" > /dev/null 2>> $LOG
  for _ in $(seq 120); do curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1 && break; running diffu-sglang-one || break; sleep 5; done
  if curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1; then draw $kind 3
    log "$kind: seconds a step: $(logs diffu-sglang-one | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '); load $(cut -d' ' -f1 /proc/loadavg)"
  else log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 8 | cut -c1-600)"; fi
  stop_all $kind
}
pkill -STOP -u "$USER" -f reread_cpu.py 2>/dev/null; sleep 20
one image3_one_server_quiet_cpu
pkill -CONT -u "$USER" -f reread_cpu.py 2>/dev/null
one image3_one_server_plain --shm-size 16g -v "$MODELS:$MODELS:ro"

front() {
  docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:$API \
      -e COMMON="$COMMON" -e SELF=diffu-sglang-front-0 -e PORT=$API \
      -e EXTRA_DENOISER_URLS="tcp://diffu-sglang-denoiser-0:31120" \
      $IMG bash -c "$FRONT_SCRIPT" > /dev/null 2>> $LOG
}
denoiser() {  # a further denoiser: pod N of the denoisers' StatefulSet is instance N + 1 (the front's own is 0)
  docker run -d --name $1 --hostname $1 --network $NET "${GPU[@]}" "${POD[@]}" $IMG \
      sglang serve $COMMON --disagg-role denoiser --disagg-instance-id "$(( ${1##*-} + 1 ))" --disagg-server-addr tcp://diffu-sglang-front-0:31000 \
      --disagg-p2p-hostname $1 --scheduler-port 31120 --master-port 31520 --num-gpus 1 --base-gpu-id 0 --log-level info > /dev/null 2>> $LOG
}
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\] work_endpoint=[^ ]*' | sort -u; }
up() { curl -s -m 2 http://127.0.0.1:$API/v1/models > /dev/null 2>&1 && [ "$(registered | wc -l)" -ge 4 ]; }

kind=image3_front_pod; log "E4 $kind: the head, the encoder, the decoder and denoiser 0 in one container on GPU 2, one further denoiser in its own; at once; card $(gpu)"
docker network create $NET > /dev/null 2>> $LOG
front; denoiser diffu-sglang-denoiser-0
for _ in $(seq 180); do up && break; running diffu-sglang-front-0 || break; sleep 5; done; sleep 10
log "$kind: the head registered: $(registered | tr '\n' ';'); dropped: $(logs diffu-sglang-front-0 | grep -c 'dropping registration'); processes in the front: $(docker exec diffu-sglang-front-0 bash -c 'ls /proc | grep -c "^[0-9]"' 2>/dev/null); card $(gpu)"
if up; then draw $kind 4
  log "$kind: pages drawn by the front's denoiser $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'), by the other $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished'); seconds a step: front $(logs diffu-sglang-front-0 | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '), other $(logs diffu-sglang-denoiser-0 | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '); what the front's /tmp holds: $(docker exec diffu-sglang-front-0 bash -c 'ls -A /tmp | tr "\n" " "; find /tmp -name "*sample*" | wc -l' 2>/dev/null | tr '\n' ' ')(the last number: sample files kept)"
  for c in $ALL; do n=$(logs $c | grep -c -i 'traceback\|FileNotFoundError'); [ "$n" -gt 0 ] && log "$kind: $c's log has $n error lines; the last: $(logs $c | grep -i 'error' | tail -n 2 | cut -c1-300 | tr '\n' ' ')"; done
  # one process of the front dies: does the container end, so that Kubernetes starts the front whole again?
  pid=$(docker exec diffu-sglang-front-0 bash -c 'for p in /proc/[0-9]*; do tr "\0" " " < $p/cmdline 2>/dev/null | grep -q -- "--disagg-role decoder" && echo ${p#/proc/}; done | sort -n | head -n 1')
  [ -n "$pid" ] && docker exec diffu-sglang-front-0 bash -c "kill -KILL $pid" 2>> $LOG; began=$(date +%s)
  for _ in $(seq 60); do running diffu-sglang-front-0 || break; sleep 2; done
  log "$kind: the decoder's process killed: the front $(running diffu-sglang-front-0 && echo 'STILL RUNS after 120 s' || echo "ended after $(( $(date +%s) - began )) s with exit code $(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-front-0)"); its last lines: $(logs diffu-sglang-front-0 | grep '^\[front\]' | tail -n 2 | tr '\n' ' ' | cut -c1-200)"
  docker logs diffu-sglang-front-0 > "$O/$kind.front_after_kill.log" 2>&1; docker rm -f diffu-sglang-front-0 > /dev/null 2>&1
  # the front again (the other denoiser kept running): does that denoiser join the new head; is the front stopped cleanly?
  front; for _ in $(seq 48); do up && break; running diffu-sglang-front-0 || break; sleep 5; done; sleep 10
  log "$kind: the front started again beside the denoiser that kept running: registered $(registered | wc -l) of 4 ($(registered | grep -o 'RoleType\.[A-Z]*\[[0-9]*\]' | tr '\n' ' ')); dropped: $(logs diffu-sglang-front-0 | grep -c 'dropping registration')"
  if up; then draw ${kind}_again 2; else log "$kind: NOT whole after the front's restart: the other denoiser's last lines: $(logs diffu-sglang-denoiser-0 | tail -n 3 | cut -c1-300 | tr '\n' ' ')"; fi
  began=$(date +%s); docker stop -t 90 diffu-sglang-front-0 > /dev/null 2>&1
  log "$kind: the front sent SIGTERM: ended after $(( $(date +%s) - began )) s with exit code $(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-front-0) (137 = killed after the 90 s allowed)"
else log "E4 FAILED to come up: the front's last lines: $(logs diffu-sglang-front-0 | tail -n 8 | cut -c1-600)"
  for c in diffu-sglang-denoiser-0; do log "$kind: $c: $(running $c && echo running || echo STOPPED); last lines: $(logs $c | tail -n 3 | cut -c1-400)"; done
fi
stop_all $kind; log "$kind: stopped; card $(gpu)"
