#!/bin/bash
# 3 Dec, after sglang_image_gpu5.sh, which found why a container drew 4 % slower than the host: not Docker, not the
# image's software. A process that had to COMPILE its GPU kernels (an empty ~/.cache) draws every later page about
# 4 % slower than one that found them: on the host with an empty HOME 2.17 s a step, the same HOME again 2.07 to
# 2.09; in a container the same two numbers. A container's /tmp starts empty, so every container was the slow kind.
# The fix is in the image (.docker/sglang.dockerfile, "THE KERNELS"): it ships the compiled kernels and its
# entrypoint copies them to ~/.cache. This check, in one pause of the pool read:
#
#   K1  why: the host with its kernels found (warm) but SGLang's replay of Triton launches switched off
#       (SGLANG_DIFFUSION_TRITON_FAST_LAUNCH=0). The replay is recorded at a kernel's first call; if a first call
#       that compiles spoils the recording, a warm server without the replay is as slow as a cold one (2.17).
#   W1  the image's own command compiles the kernels (diffu-sglang-compile-kernels: one made-up page of 2 steps) into
#       a new folder. Are they the kernels that real pages compiled (the fifth check's container, $CK/cache)?
#   B1  the image built again with that folder (--build-context kernels=...): $IMGK.
#   V1  one server of $IMGK as a pod runs it (the image's user, read-only root, no capability, /tmp empty): 3 pages.
#       The first page as fast as the next, 2.07 to 2.11 s a step, the same bytes; nothing compiled anew.
#
# And what the head does with a denoiser that is in its list but did not register. Read in orchestrator.py: the head
# hands pages to every listed denoiser in turn (round robin over free slots, 2 a denoiser) WITHOUT looking at who
# registered; to one that did not register it sends an "allocate" message first (the slow path) on a socket that
# waits for the address to answer. Two cases, with $IMGK and the front's launcher:
#   G1  listed but not there (a denoiser pod that is still starting, or EXTRA_DENOISERS too high): the front alone,
#       its head told of one further denoiser. 2 pages, one at a time: page 0 goes to the front's own denoiser, page
#       1 to the one that is not there. Does it wait? The denoiser is started 30 s later: is the page then drawn?
#   G2  there but not registered (the head started again, the denoiser kept running: the state the launcher's watch
#       on the head prevents; here the denoiser runs WITHOUT the watch): 4 pages, one at a time. Are pages 1 and 3
#       drawn by the unregistered denoiser, or do they hang?
#
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu6.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMG0=diffu-sglang:kernels0; IMGK=diffu-sglang:kernels
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above
API=30087; NET=diffu-sglang-check; CK=/home/gabriel/.cache/diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
ALL="diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0"
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
FRONT_SCRIPT=$(sed -n "/^read -r -d '' FRONT_SCRIPT/,/^EOF$/p" runs/htr/sglang_image_gpu4.sh | sed '1d;$d')
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API$1" 2>/dev/null; }
healthy() { [ "$(code /health)" = 200 ]; }
same() { for k in $(seq 0 $(( $2 - 1 ))); do r=$REF/page_$k.png; [ -f $r ] || r=$O/image2_disagg_pod/page_$k.png; [ -f $1/page_$k.png ] || { echo -n "none "; continue; }; cmp -s $1/page_$k.png $r && echo -n "yes " || echo -n "NO "; done; }
seconds() { grep '^{"page' "$1" 2>/dev/null | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"; }
draw() {  # draw KIND PAGES [SECONDS ALLOWED]
  timeout "${3:-1800}" $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(seconds $O/$1.log); the files drawn on 1 Dec: $(same $O/$1 $2); card $(gpu)"
}
steps() { clean < "$1" | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '; }
kernels() { find "$1" -type f \( -name '*.cubin' -o -name '*.so' \) 2>/dev/null | wc -l; }
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker update --restart no "$c" > /dev/null 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
host_pid=; bench=
stop_host() {
  [ -n "$host_pid" ] || return 0
  kill -INT $host_pid 2>/dev/null; for _ in $(seq 30); do kill -0 $host_pid 2>/dev/null || break; sleep 2; done; kill -TERM $host_pid 2>/dev/null
  pkill -TERM -u "$USER" -f "[s]erve --model-type diffusion --model-path $M" 2>/dev/null; sleep 10; host_pid=
}
finish() {
  [ -n "$bench" ] && kill $bench 2>/dev/null
  stop_host; stop_all image6_last
  log "finished (the image's sixth GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

docker image inspect $IMG0 > /dev/null 2>&1 || { log "sixth image check left out: no $IMG0"; trap - EXIT; exit 1; }
[ -n "$FRONT_SCRIPT" ] || { log "sixth image check left out: no front launcher in sglang_image_gpu4.sh"; trap - EXIT; exit 1; }
[ "$(kernels $CK/home)" -gt 0 ] && [ "$(kernels $CK/cache)" -gt 0 ] || { log "sixth image check left out: the fifth check's kernel folders are not there ($CK)"; trap - EXIT; exit 1; }
log "sixth image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1

# ── K1: warm, the replay of Triton launches off ─────────────────────────────────────────────────────────────────────
kind=image6_host_warm_no_fast_launch
log "$kind: on the host, HOME=$CK/home holding $(kernels $CK/home) compiled kernels, SGLANG_DIFFUSION_TRITON_FAST_LAUNCH=0; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
mkdir -p $O/$kind.cwd
( cd $O/$kind.cwd && exec env -u XDG_CACHE_HOME HOME=$CK/home SGLANG_DIFFUSION_TRITON_FAST_LAUNCH=0 CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH \
    $ENV/bin/sglang serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" > $O/$kind.server.log 2>&1 ) & host_pid=$!
for _ in $(seq 120); do healthy && break; kill -0 $host_pid 2>/dev/null || break; sleep 5; done
if healthy; then draw $kind 2; log "$kind: seconds a step: $(steps $O/$kind.server.log) (found and replayed: 2.07 to 2.09; compiled: 2.17)"
else log "$kind FAILED: no server: $(clean < $O/$kind.server.log | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
stop_host

# ── W1: the image's command compiles the kernels ────────────────────────────────────────────────────────────────────
kind=image6_compile_kernels
rm -rf $CK/fill; mkdir -p $CK/fill
log "$kind: diffu-sglang-compile-kernels in a container of $IMG0, a new folder as its ~/.cache; card $(gpu)"
began=$(date +%s)
docker run --rm --name diffu-sglang-one "${GPU[@]}" --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL \
    --security-opt no-new-privileges -v "$MODELS:$MODELS:ro" -v "$CK/fill:/tmp/.cache" $IMG0 diffu-sglang-compile-kernels $M $API > $O/$kind.log 2>&1
status=$?
keys() { ( cd "$1" && find . -type f \( -name '*.cubin' -o -name '*.so' \) | sort ); }
log "$kind: ended with $status after $(( $(date +%s) - began )) s; it says: $(clean < $O/$kind.log | grep '^diffu-sglang' | tr '\n' ' ' | cut -c1-400); the folder: $(kernels $CK/fill) compiled kernels, $(du -sh $CK/fill | cut -f1); real pages compiled $(kernels $CK/cache); in both $(comm -12 <(keys $CK/fill) <(keys $CK/cache) | wc -l), only from the made-up page $(comm -23 <(keys $CK/fill) <(keys $CK/cache) | wc -l), only from real pages $(comm -13 <(keys $CK/fill) <(keys $CK/cache) | wc -l): $(comm -13 <(keys $CK/fill) <(keys $CK/cache) | sed 's|.*/||' | tr '\n' ' ' | cut -c1-300)"
log "$kind: files of the folder that name a path of this machine: $(grep -rlE 'gabriel|/mnt/scratch' $CK/fill 2>/dev/null | wc -l)"
sleep 10
# what real pages compiled and the made-up page did not is added, so that the image ships every kernel either needed
if [ "$(kernels $CK/fill)" -gt 0 ]; then SHIP=$CK/fill; [ "$(comm -13 <(keys $CK/fill) <(keys $CK/cache) | wc -l)" -gt 0 ] && { cp -r --update=none $CK/cache/. $CK/fill/; log "$kind: the kernels of real pages added to the folder: $(kernels $CK/fill) now"; }
else SHIP=$CK/cache; log "$kind: NO kernels from the command: the image is built with the fifth check's folder (real pages)"; fi

# ── B1: the image with the kernels ──────────────────────────────────────────────────────────────────────────────────
kind=image6_build; began=$(date +%s)
docker buildx build -f .docker/sglang.dockerfile --platform linux/amd64 --build-arg BUILD_DATE=$(date -u +%FT%TZ) --build-arg VCS_REF=$(git rev-parse HEAD) \
    --build-arg VERSION=$(git describe --always) --build-context kernels=$SHIP -t $IMGK . > $O/$kind.log 2>&1
status=$?
log "$kind: docker buildx build --build-context kernels=$SHIP ended with $status after $(( $(date +%s) - began )) s; $IMGK: $(docker image inspect -f '{{.Id}} {{.Size}}' $IMGK 2>&1 | cut -c1-110) bytes; kernels in it: $(docker run --rm --entrypoint /bin/bash $IMGK -c "find /opt/kernel-cache -type f \( -name '*.cubin' -o -name '*.so' \) | wc -l; ls -ld /opt/kernel-cache | cut -c1-40" 2>&1 | tr '\n' ' ')"
[ $status = 0 ] || { log "$kind FAILED: $(tail -n 5 $O/$kind.log | cut -c1-400 | tr '\n' ' ')"; exit 1; }

# ── V1: one server of the image with its kernels, as a pod runs it ──────────────────────────────────────────────────
kind=image6_kernels_image
log "$kind: sglang serve in a container of $IMGK (the image's user, read-only root, no capability, /tmp empty); card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
docker run -d --name diffu-sglang-one "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:$API $IMGK \
    sglang serve $COMMON --num-gpus 1 --host 0.0.0.0 --port $API --output-path "" --input-save-path "" > /dev/null 2>> $LOG
incache() { docker exec diffu-sglang-one bash -c "find /tmp/.cache -type f \( -name '*.cubin' -o -name '*.so' \) | wc -l" 2>&1 | tr -d '\n'; }
for _ in $(seq 120); do healthy && break; running diffu-sglang-one || break; sleep 5; done
if healthy; then
  log "$kind: up; it says: $(logs diffu-sglang-one | grep '^diffu-sglang' | tr '\n' ' ' | cut -c1-300); kernels in its ~/.cache before a page: $(incache)"
  draw $kind 3; docker logs diffu-sglang-one > $O/$kind.running.log 2>&1
  log "$kind: seconds a step: $(steps $O/$kind.running.log) (found: 2.07 to 2.11; compiled: 2.68 then 2.17 to 2.21); kernels in its ~/.cache after 3 pages of two sizes: $(incache)"
else log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
stop_all $kind

# ── G1, G2: a denoiser in the head's list that did not register ─────────────────────────────────────────────────────
front() {
  docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:$API \
      -e COMMON="$COMMON" -e SELF=diffu-sglang-front-0 -e PORT=$API -e EXTRA_DENOISER_URLS="tcp://diffu-sglang-denoiser-0:31120" \
      $IMGK bash -c "$FRONT_SCRIPT" > /dev/null 2>> $LOG
}
plain_denoiser() {  # the guide's denoiser command alone: no watch on the head, not started again when it ends
  docker run -d --name diffu-sglang-denoiser-0 --hostname diffu-sglang-denoiser-0 --network $NET "${GPU[@]}" "${POD[@]}" $IMGK \
      sglang serve $COMMON --disagg-role denoiser --disagg-instance-id 1 --disagg-server-addr tcp://diffu-sglang-front-0:31000 \
      --disagg-p2p-hostname diffu-sglang-denoiser-0 --scheduler-port 31120 --master-port 31520 --num-gpus 1 --base-gpu-id 0 --log-level info > /dev/null 2>> $LOG
}
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | tr '\n' ' '; }
up() { healthy && [ "$(registered | wc -w)" -ge "$1" ]; }
own() { logs diffu-sglang-front-0 | grep -c "^\[denoiser\].*DenoisingStage\] $1"; }
other() { logs diffu-sglang-denoiser-0 | grep -c "DenoisingStage\] $1"; }

kind=image6_listed_absent; log "$kind: the front alone, its head told of a further denoiser that is not there; card $(gpu)"
docker network create $NET > /dev/null 2>> $LOG
began=$(date +%s); front
for _ in $(seq 360); do up 3 && break; running diffu-sglang-front-0 || break; sleep 1; done; sleep 5
if ! up 3; then log "$kind FAILED: not up: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; exit 1; fi
log "$kind: up after $(( $(date +%s) - began - 5 )) s: registered $(registered); /health $(code /health)"
timeout 600 $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$kind 2 > $O/$kind.log 2>&1 & bench=$!
for _ in $(seq 240); do [ "$(grep -c '^{"page' $O/$kind.log 2>/dev/null)" -ge 1 ] && break; sleep 1; done
sleep 30
log "$kind: page 0: seconds $(seconds $O/$kind.log); 30 s after it, page 1 is $([ "$(grep -c '^{"page' $O/$kind.log)" -ge 2 ] && echo answered || echo 'still waiting'); the front's own denoiser was handed $(own started) page(s); the head about it: $(logs diffu-sglang-front-0 | grep '^\[head\]' | grep -iv 'registered\|GET \|POST ' | tail -n 3 | cut -c1-260 | tr '\n' ' ')"
began=$(date +%s); plain_denoiser
for _ in $(seq 400); do kill -0 $bench 2>/dev/null || break; sleep 1; done
kill -0 $bench 2>/dev/null && { kill $bench; log "$kind: page 1 NOT answered $(( $(date +%s) - began )) s after the denoiser was started"; }
bench=
log "$kind: the denoiser started 30 s after page 0: seconds $(seconds $O/$kind.log) (page 1 from its request to its reply; answered $(( $(date +%s) - began )) s after the denoiser's start); the files drawn on 1 Dec: $(same $O/$kind 2); pages finished by the front's own denoiser $(own finished), by the other $(other finished); registered $(registered); the other's errors: $(logs diffu-sglang-denoiser-0 | grep -c -i 'traceback\|error')"

kind=image6_unregistered
if up 4; then
  docker logs diffu-sglang-front-0 > $O/$kind.front_before.log 2>&1
  began=$(date +%s); docker stop -t 60 diffu-sglang-front-0 > /dev/null 2>&1; docker rm -f diffu-sglang-front-0 > /dev/null 2>&1
  other_before=$(other finished); front
  for _ in $(seq 360); do up 3 && break; running diffu-sglang-front-0 || break; sleep 1; done; sleep 45
  log "$kind: the front started again beside a denoiser without the watch (it kept running: $(running diffu-sglang-denoiser-0 && echo yes || echo NO)): $(( $(date +%s) - began )) s later the head has registered $(registered)"
  draw $kind 4 480
  log "$kind: pages finished by the front's own denoiser $(own finished), by the other since the front's restart $(( $(other finished) - other_before )); the head about it: $(logs diffu-sglang-front-0 | grep '^\[head\]' | grep -i 'error\|timeout\|warn\|unknown\|slow' | tail -n 3 | cut -c1-260 | tr '\n' ' '); the other's errors: $(logs diffu-sglang-denoiser-0 | grep -c -i 'traceback\|error')"
else
  log "$kind left out: not all four registered ($(registered))"
fi
stop_all image6
