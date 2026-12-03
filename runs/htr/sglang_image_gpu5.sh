#!/bin/bash
# 3 Dec, after sglang_image_gpu4.sh: the last two cases of the front layout (deploy/sglang/disaggregated.yaml) in
# containers, with the launchers of sglang_image_gpu4.sh (read out of that file: one text for both checks).
#   F1  a further denoiser that starts again by itself while the head stays up (a crash, a node drained): does the
#       head take its second registration, and does it draw again? (Read in orchestrator.py: a registration with a
#       known address replaces the earlier one. Not run until now.)
#   F2  the whole path a production run takes, against the containers: diffu-run (Ray Data) with TWO actors sending
#       pages at the same time to the front, which hands them to its own denoiser and to the further one; 4 pages.
#       Until now the containers were sent one page at a time. The rows' JPEGs against the pages the same setting
#       drew through diffu-run on the host on 1 Dec ($O/sglang40_ray_bf16_sage_eager).
#       One card holds the front (54 GB), the further denoiser (35 GB) and the run's two readers (2 GB each): 93 of
#       96 GB. Out of memory here would be this one card's limit, not the layout's.
# Before them, the container's 4 to 5 % again. The fourth check ran the image's own software on the host, outside
# Docker: 2.09 to 2.11 s a step, the host's speed. So the software is not it. What every container run had and no
# host run: an EMPTY KERNEL CACHE. SGLang compiles its GPU kernels the first time a process draws (Triton's and its
# own, into ~/.cache/sglang and ~/.cache/sgl_diffusion); the host's were compiled on 27 Nov and every host run since
# found them, while a container starts with an empty /tmp. Is a process that had to compile slower for the rest of
# its life than one that found them? Two pages each (the second page is the measure where the first compiles):
#   C1  the host's environment with an empty HOME: compiles.          C2  the same HOME again: finds them.
#   C3  a container with an empty cache folder mounted: compiles.     C4  the same folder again: finds them.
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu5.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMG=diffu-sglang:dev; B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; MM=$MODELS/moss-diffu-moss-above
API=30087; NET=diffu-sglang-check; RAY=$O/image5_ray4; OURPATH=$PATH
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
ALL="diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0"
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
FRONT_SCRIPT=$(sed -n "/^read -r -d '' FRONT_SCRIPT/,/^EOF$/p" runs/htr/sglang_image_gpu4.sh | sed '1d;$d')
DENOISER_SCRIPT=$(sed -n "/^read -r -d '' DENOISER_SCRIPT/,/^EOF$/p" runs/htr/sglang_image_gpu4.sh | sed '1d;$d')
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API$1" 2>/dev/null; }
same() { for k in $(seq 0 $(( $2 - 1 ))); do r=$REF/page_$k.png; [ -f $r ] || r=$O/image2_disagg_pod/page_$k.png; cmp -s $1/page_$k.png $r && echo -n "yes " || echo -n "NO "; done; }
draw() {  # draw KIND PAGES
  $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(grep '^{"page' $O/$1.log | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"); the files drawn on 1 Dec: $(same $O/$1 $2); card $(gpu)"
}
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker update --restart no "$c" > /dev/null 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
host_pid=
stop_host() {
  [ -n "$host_pid" ] || return 0
  kill -INT $host_pid 2>/dev/null; for _ in $(seq 30); do kill -0 $host_pid 2>/dev/null || break; sleep 2; done; kill -TERM $host_pid 2>/dev/null
  pkill -TERM -u "$USER" -f "[s]erve --model-type diffusion --model-path $M" 2>/dev/null; sleep 10; host_pid=
}
steps() { clean < "$1" | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '; }
finish() {
  stop_host; stop_all image5_last
  log "finished (the image's fifth GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

docker image inspect $IMG > /dev/null 2>&1 || { log "fifth image check left out: no $IMG"; trap - EXIT; exit 1; }
[ -n "$FRONT_SCRIPT" ] && [ -n "$DENOISER_SCRIPT" ] || { log "fifth image check left out: no launchers in sglang_image_gpu4.sh"; trap - EXIT; exit 1; }
log "fifth image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1

# ── the kernel cache, empty and filled ──────────────────────────────────────────────────────────────────────────────
healthy() { [ "$(code /health)" = 200 ]; }
host() {  # host KIND HOME: the host's environment, its caches below HOME
  local kind=$1 home=$2
  log "$kind: on the host, HOME=$home holding $(find $home -name '*.so' -o -name '*.cubin' 2>/dev/null | wc -l) compiled kernels; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
  mkdir -p $O/$kind.cwd
  ( cd $O/$kind.cwd && exec env -u XDG_CACHE_HOME HOME=$home CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH \
      $ENV/bin/sglang serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" > $O/$kind.server.log 2>&1 ) & host_pid=$!
  for _ in $(seq 120); do healthy && break; kill -0 $host_pid 2>/dev/null || break; sleep 5; done
  if healthy; then draw $kind 2; log "$kind: seconds a step: $(steps $O/$kind.server.log); HOME now holds $(find $home -name '*.so' -o -name '*.cubin' 2>/dev/null | wc -l) compiled kernels, $(du -sh $home 2>/dev/null | cut -f1)"
  else log "$kind FAILED: no server: $(clean < $O/$kind.server.log | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
  stop_host
}
one() {  # one KIND CACHE: one server in a container, the folder CACHE of the host as its ~/.cache
  local kind=$1 cache=$2
  log "$kind: in a container, its ~/.cache holding $(find $cache -name '*.so' -o -name '*.cubin' 2>/dev/null | wc -l) compiled kernels; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
  docker run -d --name diffu-sglang-one "${GPU[@]}" --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL \
      --security-opt no-new-privileges -v "$MODELS:$MODELS:ro" -v "$cache:/tmp/.cache" -p 127.0.0.1:$API:$API $IMG \
      sglang serve $COMMON --num-gpus 1 --host 0.0.0.0 --port $API --output-path "" --input-save-path "" > /dev/null 2>> $LOG
  for _ in $(seq 120); do healthy && break; running diffu-sglang-one || break; sleep 5; done
  if healthy; then draw $kind 2; docker logs diffu-sglang-one > $O/$kind.running.log 2>&1
    log "$kind: seconds a step: $(steps $O/$kind.running.log); the folder now holds $(find $cache -name '*.so' -o -name '*.cubin' 2>/dev/null | wc -l) compiled kernels, $(du -sh $cache 2>/dev/null | cut -f1)"
  else log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
  stop_all $kind
}
# on the local disk, as the host's own ~/.cache is ($O is a network folder); kept at the end, to compare the kernels
CK=/home/gabriel/.cache/diffu-sglang-check
rm -rf $CK; mkdir -p $CK/home $CK/cache
host image5_host_cold $CK/home
host image5_host_warm $CK/home
one image5_container_cold $CK/cache
one image5_container_warm $CK/cache

# ── the front's last two cases ──────────────────────────────────────────────────────────────────────────────────────
front() {
  docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:$API \
      -e COMMON="$COMMON" -e SELF=diffu-sglang-front-0 -e PORT=$API -e EXTRA_DENOISER_URLS="tcp://diffu-sglang-denoiser-0:31120" \
      $IMG bash -c "$FRONT_SCRIPT" > /dev/null 2>> $LOG
}
denoiser() {
  docker run -d --name $1 --hostname $1 --network $NET --restart always "${GPU[@]}" "${POD[@]}" \
      -e COMMON="$COMMON" -e SELF=$1 -e FRONT=diffu-sglang-front-0 -e HEAD_PORT=$API -e INSTANCE="$(( ${1##*-} + 1 ))" \
      $IMG bash -c "$DENOISER_SCRIPT" > /dev/null 2>> $LOG
}
registrations() { logs diffu-sglang-front-0 | grep -c "registered RoleType\.$1"; }
up() { [ "$(code /health)" = 200 ] && [ "$(logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | wc -l)" -ge 4 ]; }
drawn() { echo "by the front's denoiser $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'), by the other $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished')"; }

kind=image5_front; log "$kind: the front and one further denoiser, at once; card $(gpu)"
docker network create $NET > /dev/null 2>> $LOG
began=$(date +%s); front; denoiser diffu-sglang-denoiser-0
for _ in $(seq 360); do up && break; running diffu-sglang-front-0 || break; sleep 1; done; sleep 10
if ! up; then log "$kind FAILED: not up: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; exit 1; fi
log "$kind: up after $(( $(date +%s) - began - 10 )) s; card $(gpu)"

# F1: the further denoiser starts again while the head stays up
kind=image5_denoiser_restart
pid=$(docker exec diffu-sglang-denoiser-0 bash -c 'for p in /proc/[0-9]*; do a=$(tr "\0" "\n" < $p/cmdline 2>/dev/null | head -n 1); case "$a" in *python*) tr "\0" " " < $p/cmdline | grep -q -- "--disagg-role denoiser " && echo ${p#/proc/};; esac; done | sort -n | head -n 1')
before=$(registrations 'DENOISER\[1\]'); began=$(date +%s)
[ -n "$pid" ] && docker exec diffu-sglang-denoiser-0 bash -c "kill -KILL $pid" 2>> $LOG
for _ in $(seq 240); do [ "$(registrations 'DENOISER\[1\]')" -gt "$before" ] && break; sleep 1; done
log "$kind: the further denoiser's server killed (PID ${pid:-none}): its container started again $(docker inspect -f '{{.RestartCount}}' diffu-sglang-denoiser-0) time(s); registrations of DENOISER[1] at the head: $before before, $(registrations 'DENOISER\[1\]') after $(( $(date +%s) - began )) s; it says: $(logs diffu-sglang-denoiser-0 | grep '^\[denoiser\]' | tr '\n' ' ')"
sleep 10; draw $kind 2
log "$kind: pages drawn $(drawn) (the other's count is since its container was made: both of its lives)"

# F2: diffu-run, two actors at a time
kind=image5_ray4
rm -rf $RAY; mkdir -p $RAY; head -n 4 $B/set40/jobs.jsonl > $RAY/run.jsonl
echo '{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}' > $RAY/draw.json
front_before=$(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'); other_before=$(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished')
log "$kind: diffu-run, 4 pages, two actors; card $(gpu)"
began=$(date +%s)
# RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: under `uv run` Ray would package the working directory, which holds data/htr
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout 2400 uv run diffu-run --jobs $RAY/run.jsonl --out $RAY/out \
    --model $MM --draw-settings $RAY/draw.json --gpus 1 --actors-per-gpu 2 --sglang-url http://127.0.0.1:$API > $RAY/run.log 2>&1 \
  && log "$kind: diffu-run ended in $(( $(date +%s) - began )) s; card $(gpu)" || log "$kind FAILED: $(grep -v '^ *$' $RAY/run.log | tail -n 8 | cut -c1-600 | tr '\n' ' ')"
log "$kind: pages drawn in this run by the front's denoiser $(( $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished') - front_before )), by the other $(( $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished') - other_before )); the table: $(CUDA_VISIBLE_DEVICES= RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -I - <<PY 2>&1 | tail -n 8 | tr '\n' ';'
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
log "$kind: errors in the logs: front $(logs diffu-sglang-front-0 | grep -c -i 'traceback\|out of memory'), other $(logs diffu-sglang-denoiser-0 | grep -c -i 'traceback\|out of memory'), run $(grep -c -i 'traceback\|out of memory' $RAY/run.log)"
stop_all image5
