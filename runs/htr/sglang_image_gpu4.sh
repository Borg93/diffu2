#!/bin/bash
# 3 Dec, after sglang_image_gpu3.sh. Two things, in one pause of the pool read.
#
# PART A, the front's failures (deploy/sglang/disaggregated.yaml). The third check drew the pages of the front
# layout (the head, the encoder, the decoder and denoiser 0 in one container, one further denoiser in its own) and
# stopped it cleanly (SIGTERM: 2 s, exit code 0). It also found that A ROLE REGISTERS WITH THE HEAD ONCE, when it
# starts (read: scheduler_mixin.py, _init_disagg_transfer_manager; no heartbeat): after the front had been started
# again, the denoiser that had kept running was not registered (3 of 4, four minutes waited) and the head gave it
# no page, with nothing in any log to say so. Its test of a process dying was wrong (it sent the signal to PID 1).
# So the further denoisers get a launcher that watches the head (DENOISER_SCRIPT), and here:
#   E5  the front and one further denoiser (restarted by Docker when it ends not zero, as Kubernetes would), at
#       once: 2 pages, the head's /liveness asked twice a second meanwhile (does it answer while pages are drawn?).
#       Then the decoder's process in the front killed: does the front end, how fast? Does the denoiser notice and
#       start again? The front started again: do all four register, how long is the head silent? 2 pages again.
#       Then both stopped (SIGTERM). Then the front ALONE (no further denoiser: a whole server on one GPU): 1 page.
#
# PART B, why the image draws 4 to 5 % slower than the host: one server in a container takes 2.17 to 2.23 s a step
# where the host's takes 2.09 to 2.11 s, in the denoising loop alone (the text encoder's and the VAE's stages take
# the same time), the pages the same bytes. Ruled out: the card (the same clock and temperature under its power
# cap), the thread count (the host with OMP_NUM_THREADS=8 on 1 Dec: 2.07 to 2.11 s), Docker's system-call filter,
# the pod's hardening, this session's CPU work, the packages (the same 237 at the same versions), SageAttention's
# build (its GPU code is the same bytes), the run-time kernels (the same build key). What still differs: the Python
# interpreter (the image's is uv's 3.12.14 built by Clang, the host's Ubuntu's 3.12.3 built by GCC) and Docker.
#   T1  the image's software on the host, outside Docker: /opt/venv and /opt/python copied out of the image ($SW).
#       Slow as the container: the cause is in the image's software. Fast as the host: the cause is Docker.
#   T2  the container with its isolation off, as far as that goes without showing it another GPU: the host's
#       process, IPC, network and control-group namespaces, no system-call filter, no AppArmor profile, no limit on
#       locked memory. (Not --privileged: that would show the container every GPU.)
#   T3  the host's environment as on 3 Dec 09:15, the reference of this half hour.
#
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu4.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMG=diffu-sglang:dev; B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
SW=/home/gabriel/.cache/diffu-sglang-image-sw
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; API=30087; NET=diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
ALL="diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0"
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
steps() { clean < "$1" | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API$1" 2>/dev/null; }
# the pages of 1 Dec: pages 0 to 2 are http3_sage_eager_a's files; page 3 is the second check's (the 1 Dec Ray run's
# page 3 once encoded as the table encodes it)
same() { for k in $(seq 0 $(( $2 - 1 ))); do r=$REF/page_$k.png; [ -f $r ] || r=$O/image2_disagg_pod/page_$k.png; cmp -s $1/page_$k.png $r && echo -n "yes " || echo -n "NO "; done; }
draw() {  # draw KIND PAGES
  $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(grep '^{"page' $O/$1.log | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"); the files drawn on 1 Dec: $(same $O/$1 $2); card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
}
host_pid=; state_pid=
stop_host() {
  [ -n "$host_pid" ] || return 0
  kill -INT $host_pid 2>/dev/null; for _ in $(seq 30); do kill -0 $host_pid 2>/dev/null || break; sleep 2; done; kill -TERM $host_pid 2>/dev/null
  pkill -TERM -u "$USER" -f "[s]erve --model-type diffusion --model-path $M" 2>/dev/null; sleep 10; host_pid=
}
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker update --restart no "$c" > /dev/null 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
finish() {
  stop_host; stop_all image4_last; [ -n "$state_pid" ] && kill $state_pid 2>/dev/null; rm -f $O/image4_polling
  log "finished (the image's fourth GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

# The front's launcher, the text deploy/sglang/disaggregated.yaml gives bash (there with the pod's DNS names): the
# encoder, the decoder, denoiser 0 and the head as four processes, each line of their logs marked with the role;
# SIGTERM passed on to the four; and the container ends, not zero, as soon as one of them ends, so that it is started
# whole again. The head's list of denoisers: the front's own first, then the others (EXTRA_DENOISER_URLS). The head
# starts 15 s after the roles: a front that starts again is then silent for longer than the 12 s a further denoiser
# needs at most to notice (DENOISER_SCRIPT). It costs nothing: the roles load for longer than that.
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
sleep 15 & wait $!
[ $stopping = 0 ] && role head --disagg-role server --scheduler-port 31000 --host 0.0.0.0 --port "$PORT" --output-path "" --input-save-path "" \
    --encoder-urls "tcp://$SELF:31110" --denoiser-urls "tcp://$SELF:31120${EXTRA_DENOISER_URLS:+;$EXTRA_DENOISER_URLS}" \
    --decoder-urls "tcp://$SELF:31130" --disagg-timeout 1200
[ $stopping = 0 ] && { wait -n "${pids[@]}"; code=$?; }
if [ $stopping = 1 ]; then echo "[front] asked to stop: the processes were sent SIGTERM"  # once: a second one may cut a clean stop short
else echo "[front] a process ended by itself (status $code): stopping the others"; kill -TERM "${pids[@]}" 2>/dev/null; fi
wait "${pids[@]}" 2>/dev/null
[ $stopping = 1 ] && exit 0 || exit 1
EOF

# A further denoiser's launcher, the manifest's too. A role registers with the head once, when it starts. A head that
# has started again knows nothing of this denoiser and hands it no page, and no log says so. So: once the head has
# answered, if it stops answering (3 times in a row: 12 s at most), end; the container is started again and registers
# anew. A denoiser that starts before the head waits for it for as long as it takes.
read -r -d '' DENOISER_SCRIPT <<'EOF'
sglang serve $COMMON --disagg-role denoiser --disagg-instance-id "$INSTANCE" --disagg-server-addr "tcp://$FRONT:31000" \
    --disagg-p2p-hostname "$SELF" --scheduler-port 31120 --master-port 31520 --num-gpus 1 --base-gpu-id 0 --log-level info &
pid=$!; stopping=0; nap=
trap 'stopping=1; kill -TERM $pid 2>/dev/null' TERM INT
head_answers() {
  timeout 2 bash -c 'exec 3<>"/dev/tcp/$0/$1" && printf "GET /liveness HTTP/1.0\r\n\r\n" >&3 && IFS= read -r line <&3 && [[ $line == *" 200"* ]]' "$FRONT" "$HEAD_PORT" 2> /dev/null
}
seen=0; missed=0
while [ $stopping = 0 ]; do
  if head_answers; then [ $seen = 0 ] && echo "[denoiser] the head answers"; seen=1; missed=0; elif [ $seen = 1 ]; then missed=$((missed + 1)); fi
  if [ $missed -ge 3 ]; then
    echo "[denoiser] the head stopped answering: ending, to register again when it is back"
    kill -TERM $pid 2> /dev/null; wait $pid 2> /dev/null; exit 1
  fi
  sleep 2 & nap=$!
  wait -n $pid $nap
  kill -0 $pid 2> /dev/null || break
done
[ -n "$nap" ] && kill $nap 2> /dev/null
wait $pid 2> /dev/null; code=$?
if [ $stopping = 1 ]; then echo "[denoiser] asked to stop: stopped"; exit 0; fi
echo "[denoiser] the server ended by itself (status $code)"; exit 1
EOF

docker image inspect $IMG > /dev/null 2>&1 || { log "fourth image check left out: no $IMG"; trap - EXIT; exit 1; }
[ -x $SW/venv/bin/python ] || { log "fourth image check left out: no copy of the image's software in $SW"; trap - EXIT; exit 1; }
log "fourth image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1
( while true; do nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,clocks.current.graphics --format=csv,noheader -i 2; sleep 5; done >> $O/image4_gpu_state.csv 2>/dev/null ) & state_pid=$!

# ── PART A ──────────────────────────────────────────────────────────────────────────────────────────────────────────
front() {  # front [EXTRA_DENOISER_URLS]
  docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:$API \
      -e COMMON="$COMMON" -e SELF=diffu-sglang-front-0 -e PORT=$API -e EXTRA_DENOISER_URLS="${1:-}" \
      $IMG bash -c "$FRONT_SCRIPT" > /dev/null 2>> $LOG
}
denoiser() {  # a further denoiser: pod N of the denoisers' StatefulSet is instance N + 1 (the front's own is 0)
  docker run -d --name $1 --hostname $1 --network $NET --restart on-failure "${GPU[@]}" "${POD[@]}" \
      -e COMMON="$COMMON" -e SELF=$1 -e FRONT=diffu-sglang-front-0 -e HEAD_PORT=$API -e INSTANCE="$(( ${1##*-} + 1 ))" \
      $IMG bash -c "$DENOISER_SCRIPT" > /dev/null 2>> $LOG
}
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\] work_endpoint=[^ ]*' | sort -u; }
up() { [ "$(code /v1/models)" = 200 ] && [ "$(registered | wc -l)" -ge "$1" ]; }
python_pid() {  # python_pid CONTAINER ROLE: the role's sglang process (its interpreter, not the shell that holds the launcher's text)
  docker exec "$1" bash -c 'for p in /proc/[0-9]*; do a=$(tr "\0" "\n" < $p/cmdline 2>/dev/null | head -n 1); case "$a" in *python*) tr "\0" " " < $p/cmdline | grep -q -- "--disagg-role '"$2"' " && echo ${p#/proc/};; esac; done | sort -n | head -n 1'
}
poll_liveness() {  # twice a second while $O/image4_polling exists: the code and the seconds of each answer
  touch $O/image4_polling
  ( while [ -f $O/image4_polling ]; do curl -s -m 10 -o /dev/null -w '%{http_code} %{time_total}\n' http://127.0.0.1:$API/liveness 2>/dev/null || echo "000 10"; sleep 0.5; done > $1 ) &
}
polled() { rm -f $O/image4_polling; sleep 1; python3 -c "
import sys
rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
bad = [r for r in rows if r[0] != '200']; t = sorted(float(r[1]) for r in rows)
print(f'{len(rows)} asked, {len(bad)} not 200, slowest {t[-1]:.3f} s, median {t[len(t) // 2]:.3f} s' if rows else 'nothing asked')" "$1"; }

kind=image4_front; log "E5 $kind: the front and one further denoiser with its head watch, at once; card $(gpu)"
docker network create $NET > /dev/null 2>> $LOG
began=$(date +%s); front "tcp://diffu-sglang-denoiser-0:31120"; denoiser diffu-sglang-denoiser-0
alive=; for _ in $(seq 360); do [ -z "$alive" ] && [ "$(code /liveness)" = 200 ] && alive=$(( $(date +%s) - began )); up 4 && break; running diffu-sglang-front-0 || break; sleep 1; done; whole=$(( $(date +%s) - began )); sleep 10
log "$kind: the head answered /liveness after ${alive:-?} s, all four registered after $whole s: $(registered | grep -o 'RoleType\.[A-Z]*\[[0-9]*\]' | tr '\n' ' '); dropped: $(logs diffu-sglang-front-0 | grep -c 'dropping registration'); /health $(code /health), /liveness $(code /liveness), /v1/models $(code /v1/models); the denoiser says: $(logs diffu-sglang-denoiser-0 | grep '^\[denoiser\]' | tr '\n' ' ')"
if up 4; then
  poll_liveness $O/$kind.liveness.txt; draw $kind 2
  log "$kind: /liveness while the pages were drawn: $(polled $O/$kind.liveness.txt); pages drawn by the front's denoiser $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'), by the other $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished'); temporary folders in the other's /tmp: $(docker exec diffu-sglang-denoiser-0 bash -c 'ls -d /tmp/tmp* 2>/dev/null | wc -l')"
  # one process of the front dies: does the container end, so that it is started whole again?
  pid=$(python_pid diffu-sglang-front-0 decoder)
  log "$kind: the decoder's process in the front: PID ${pid:-none} ($(docker exec diffu-sglang-front-0 bash -c "tr '\0' ' ' < /proc/${pid:-0}/cmdline 2>/dev/null | cut -c1-60"))"
  [ -n "$pid" ] && docker exec diffu-sglang-front-0 bash -c "kill -KILL $pid" 2>> $LOG; began=$(date +%s)
  for _ in $(seq 120); do running diffu-sglang-front-0 || break; sleep 1; done
  log "$kind: the decoder's process killed: the front $(running diffu-sglang-front-0 && echo 'STILL RUNS after 120 s' || echo "ended after $(( $(date +%s) - began )) s with exit code $(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-front-0)"); its last lines: $(logs diffu-sglang-front-0 | grep '^\[front\]' | tail -n 2 | tr '\n' ' ')"
  docker logs diffu-sglang-front-0 > "$O/$kind.front_after_kill.log" 2>&1; docker rm -f diffu-sglang-front-0 > /dev/null 2>&1
  # the further denoiser: does it notice that the head is gone, and start again?
  for _ in $(seq 60); do [ "$(docker inspect -f '{{.RestartCount}}' diffu-sglang-denoiser-0 2>/dev/null)" -ge 1 ] 2>/dev/null && break; sleep 1; done
  log "$kind: the further denoiser $(( $(date +%s) - began )) s after the kill: started again $(docker inspect -f '{{.RestartCount}}' diffu-sglang-denoiser-0 2>/dev/null) time(s); it says: $(logs diffu-sglang-denoiser-0 | grep '^\[denoiser\]' | tr '\n' ' ')"
  # the front again, as Kubernetes starts its container again
  began=$(date +%s); front "tcp://diffu-sglang-denoiser-0:31120"
  alive=; for _ in $(seq 360); do [ -z "$alive" ] && [ "$(code /liveness)" = 200 ] && alive=$(( $(date +%s) - began )); up 4 && break; running diffu-sglang-front-0 || break; sleep 1; done; whole=$(( $(date +%s) - began )); sleep 10
  log "$kind: the front started again: /liveness after ${alive:-?} s; registered $(registered | wc -l) of 4 after $whole s ($(registered | grep -o 'RoleType\.[A-Z]*\[[0-9]*\]' | tr '\n' ' ')); the denoiser started again $(docker inspect -f '{{.RestartCount}}' diffu-sglang-denoiser-0 2>/dev/null) time(s) in all"
  if up 4; then draw ${kind}_again 2
    log "$kind: after the restart, pages drawn by the front's denoiser $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'), by the other since its own restart $(logs diffu-sglang-denoiser-0 | awk '/the head stopped answering/{n=0} /DenoisingStage\] finished/{n++} END{print n+0}')"
  else log "$kind: NOT whole after the front's restart; the denoiser's last lines: $(logs diffu-sglang-denoiser-0 | grep -v 'it/s\]' | tail -n 3 | cut -c1-200 | tr '\n' ' ')"; fi
  began=$(date +%s); docker stop -t 90 diffu-sglang-denoiser-0 > /dev/null 2>&1
  log "$kind: the further denoiser sent SIGTERM: ended after $(( $(date +%s) - began )) s with exit code $(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-denoiser-0); it says: $(logs diffu-sglang-denoiser-0 | grep '^\[denoiser\]' | tail -n 1)"
  began=$(date +%s); docker stop -t 90 diffu-sglang-front-0 > /dev/null 2>&1
  log "$kind: the front sent SIGTERM: ended after $(( $(date +%s) - began )) s with exit code $(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-front-0); its last lines: $(logs diffu-sglang-front-0 | grep '^\[front\]' | tail -n 1)"
else
  log "E5 FAILED: not up. front: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' ')"
fi
stop_all $kind

kind=image4_front_alone; log "$kind: the front with no further denoiser, a whole server on one GPU; card $(gpu)"
docker network create $NET > /dev/null 2>> $LOG
front ""; for _ in $(seq 360); do up 3 && break; running diffu-sglang-front-0 || break; sleep 1; done; sleep 10
if up 3; then log "$kind: registered: $(registered | grep -o 'RoleType\.[A-Z]*\[[0-9]*\]' | tr '\n' ' '); card $(gpu)"; draw $kind 1
  log "$kind: seconds a step: $(logs diffu-sglang-front-0 | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' ')"
else log "$kind FAILED: not up: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
stop_all $kind

# ── PART B ──────────────────────────────────────────────────────────────────────────────────────────────────────────
healthy() { [ "$(code /health)" = 200 ]; }
host() {  # a server on the host: host KIND INTERPRETER
  local kind=$1; shift
  log "$kind: on the host: $($1 -VV 2>&1 | head -n 1 | cut -c1-60); card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
  mkdir -p $O/$kind.cwd
  ( cd $O/$kind.cwd && CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH \
      exec "$1" -c "import sys; from sglang.cli.main import main; sys.exit(main())" serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" > $O/$kind.server.log 2>&1 ) & host_pid=$!
  for _ in $(seq 120); do healthy && break; kill -0 $host_pid 2>/dev/null || break; sleep 5; done
  if healthy; then draw $kind 3
    log "$kind: seconds a step: $(steps $O/$kind.server.log); the packages the server ran: $(clean < $O/$kind.server.log | grep -o '/[^ ]*site-packages/torch/jit' | head -n 1)"
  else log "$kind FAILED: no server: $(clean < $O/$kind.server.log | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
  stop_host
}

# T1: the image's interpreter and packages, on the host (ninja and nvcc, if a kernel is built, are the host's)
host image4_image_software_on_host $SW/venv/bin/python

# T2: the container, its isolation off
kind=image4_container_isolation_off
log "$kind: sglang serve in a container with the host's namespaces, no filter, no profile; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
docker run -d --name diffu-sglang-one "${GPU[@]}" --user 10001:10001 --pid host --ipc host --network host --cgroupns host \
    --security-opt seccomp=unconfined --security-opt apparmor=unconfined --ulimit memlock=-1:-1 -v "$MODELS:$MODELS:ro" $IMG \
    sglang serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" > /dev/null 2>> $LOG
for _ in $(seq 120); do healthy && break; running diffu-sglang-one || break; sleep 5; done
if healthy; then
  log "$kind: GPUs the container sees: $(docker exec diffu-sglang-one nvidia-smi --query-gpu=index --format=csv,noheader 2>&1 | wc -l) (must be 1)"
  draw $kind 3
  docker logs diffu-sglang-one > $O/$kind.running.log 2>&1; log "$kind: seconds a step: $(steps $O/$kind.running.log)"
else log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
stop_all $kind

# T3: the host's own environment, the reference
host image4_host_reference $ENV/bin/python
