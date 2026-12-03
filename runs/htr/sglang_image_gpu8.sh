#!/bin/bash
# 3 Dec, after sglang_image_gpu7.sh. What the seventh check measured: SGLang's fused norm kernels cannot be left out
# (the norms in torch draw the same bytes at 2.52 s a step for 2.09 s, 72 s a page for 60.4 s). They are compiled
# anew for every number of tokens (M, and SEQ, are tl.constexpr), which costs about 2 s at the first step of every
# page whose prompt length or size the kernel cache has not seen. The 40 test pages are 40 different shapes (22 page
# sizes, every prompt its own length): in a labelled run nearly every page is such a page, so SGLang as shipped draws
# a page in about 63 s, not the 60.4 s every benchmark until now showed by drawing the same pages again.
# Those two arguments only mask rows and find a token's modulation row: the plugin now jits SGLang's own three
# kernel functions again with them passed at launch (packages/sglang_moss, norms.py; DIFFU_SGLANG_COMPILE_NORMS_ONCE,
# 1 by default), so one compiled kernel serves every page. Here:
#
#   M1  the three kernels and their twins on 40 cases (rows that fill the kernels' blocks and rows that do not, one
#       sample and several): the same bits as SGLang's kernels and as SGLang's torch arithmetic? how many kernels
#       each compiles; the time of a launch at a page's size.
#   Y1  SGLang's kernels (=0), an EMPTY kernel cache, pages 0 to 3 (each a shape of its own).
#   Y2  the twins (=1), an EMPTY kernel cache, pages 0 to 5: the seconds a page after the first, each page's first
#       step, the kernels compiled, the bytes (pages 0 to 3 against Y1 and against 1 Dec).
#   then the image built from the working tree (the plugin a layer of its own), and
#   V3  one server of it as a pod runs it: 3 pages.
#   F3  deploy/sglang/disaggregated.yaml's OWN two launchers, read out of the file, in containers named and
#       addressed as its pods are (the Kubernetes DNS names as network aliases; the pod's user, read-only root, no
#       capability): the front and one further denoiser started together, then diffu-run (Ray Data), two actors,
#       6 pages.
#   F4  the further denoiser killed while it draws a page (a pod evicted): what does the page's request get, and
#       when? Then the denoiser started again, as Kubernetes starts its pod again: registered again? do both draw?
#       Then both asked to stop (SIGTERM), as a pod is.
#
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu8.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMGO=diffu-sglang:once
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; MM=$MODELS/moss-diffu-moss-above
API=30087; NET=diffu-sglang-check; CK=/home/gabriel/.cache/diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
NS=htr; DOMAIN=$NS.svc.cluster.local
FRONT_DNS=diffu-sglang-front-0.diffu-sglang-front.$DOMAIN; DENOISER_DNS=diffu-sglang-denoiser-0.diffu-sglang-denoiser.$DOMAIN
ALL="diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0"
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API$1" 2>/dev/null; }
healthy() { [ "$(code /health)" = 200 ]; }
same() { for k in $(seq 0 $(( $2 - 1 ))); do r=$REF/page_$k.png; [ -f $r ] || r=$O/image2_disagg_pod/page_$k.png; [ -f $r ] || { echo -n "- "; continue; }; [ -f $1/page_$k.png ] || { echo -n "none "; continue; }; cmp -s $1/page_$k.png $r && echo -n "yes " || echo -n "NO "; done; }
same_as() { for k in $(seq 0 $(( $3 - 1 ))); do [ -f $1/page_$k.png ] && [ -f $2/page_$k.png ] || { echo -n "none "; continue; }; cmp -s $1/page_$k.png $2/page_$k.png && echo -n "yes " || echo -n "NO "; done; }
seconds() { grep '^{"page' "$1" 2>/dev/null | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"; }
draw() {  # draw KIND PAGES
  rm -rf $O/$1; $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(seconds $O/$1.log); the files drawn on 1 Dec (pages 0 to 3): $(same $O/$1 $2); card $(gpu)"
}
steps() { clean < "$1" | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '; }
# of each page's progress bar: the seconds of its first step, and of all 28
firsts() { clean < "$1" | tr '\r' '\n' | grep -E '\| (1|28)/28 \[' | python3 -c "
import re, sys
def secs(t):
    parts = [int(p) for p in t.split(':')]
    return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]
out, first = [], None
for line in sys.stdin:
    m = re.search(r'\| (1|28)/28 \[([0-9:]+)<', line)
    if not m: continue
    if m.group(1) == '1': first = re.search(r'([0-9.]+)s/it', line).group(1)
    elif first is not None: out.append(f'{first} then {secs(m.group(2))}'); first = None
print('; '.join(out))"; }
kernels() { find "$1" -type f \( -name '*.cubin' -o -name '*.so' \) 2>/dev/null | wc -l; }
said() { clean < "$1" | grep -c "$2"; }
host_pid=
stop_host() {
  [ -n "$host_pid" ] || return 0
  kill -INT $host_pid 2>/dev/null; for _ in $(seq 30); do kill -0 $host_pid 2>/dev/null || break; sleep 2; done; kill -TERM $host_pid 2>/dev/null
  pkill -TERM -u "$USER" -f "[s]erve --model-type diffusion --model-path $M" 2>/dev/null; sleep 10; host_pid=
}
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
finish() {
  stop_host; stop_all image8_last
  log "finished (the image's eighth GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

log "eighth image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1

# ── M1: the kernels and their twins, bit for bit ────────────────────────────────────────────────────────────────────
kind=image8_twins
rm -rf $CK/home_micro; mkdir -p $CK/home_micro
( cd $O && exec env -u XDG_CACHE_HOME HOME=$CK/home_micro CUDA_VISIBLE_DEVICES=2 CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH \
    timeout 1200 $PY /home/gabriel/Desktop/diffu2/runs/htr/moss_bench/norm_twins_check.py > $O/$kind.json 2> $O/$kind.err ); status=$?
log "$kind: ended with $status: $(tail -n 1 $O/$kind.json | cut -c1-1800)"
[ $status = 0 ] || { log "$kind FAILED: $(clean < $O/$kind.err | tail -n 6 | cut -c1-600 | tr '\n' ' ')"; exit 1; }

# ── Y1, Y2: pages no kernel cache has seen ──────────────────────────────────────────────────────────────────────────
host() {  # host KIND HOME ONCE PAGES: the host's environment (the plugin as the working tree has it)
  local kind=$1 home=$2 once=$3 pages=$4
  log "$kind: on the host, DIFFU_SGLANG_COMPILE_NORMS_ONCE=$once, HOME=$home holding $(kernels $home) compiled kernels; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
  mkdir -p $O/$kind.cwd
  ( cd $O/$kind.cwd && exec env -u XDG_CACHE_HOME HOME=$home DIFFU_SGLANG_COMPILE_NORMS_ONCE=$once CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH \
      $ENV/bin/sglang serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" > $O/$kind.server.log 2>&1 ) & host_pid=$!
  for _ in $(seq 120); do healthy && break; kill -0 $host_pid 2>/dev/null || break; sleep 5; done
  if healthy; then draw $kind $pages
    log "$kind: seconds a step: $(steps $O/$kind.server.log); a page's first step then all 28, seconds: $(firsts $O/$kind.server.log); HOME now holds $(kernels $home) compiled kernels; the plugin said it compiles once: $(said $O/$kind.server.log 'compiled once') time(s); SGLang's gate gave up a fast path: $(said $O/$kind.server.log 'MOSSImage.*fast path') time(s)"
  else log "$kind FAILED: no server: $(clean < $O/$kind.server.log | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
  stop_host
}
rm -rf $CK/home_y1 $CK/home_y2; mkdir -p $CK/home_y1 $CK/home_y2
host image8_sglang_kernels_cold $CK/home_y1 0 4
host image8_compiled_once_cold $CK/home_y2 1 6
log "image8: the twins' pages 0 to 3 are the files SGLang's kernels drew just now: $(same_as $O/image8_compiled_once_cold $O/image8_sglang_kernels_cold 4)"
[ "$(same_as $O/image8_compiled_once_cold $O/image8_sglang_kernels_cold 4)" = "yes yes yes yes " ] || { log "image8 STOPPED: the twins do not draw SGLang's bytes: the image is not built"; exit 1; }

# ── the image, the plugin a layer of its own ────────────────────────────────────────────────────────────────────────
kind=image8_build; began=$(date +%s)
docker buildx build -f .docker/sglang.dockerfile --platform linux/amd64 --build-arg BUILD_DATE=$(date -u +%FT%TZ) --build-arg VCS_REF=$(git rev-parse HEAD) \
    --build-arg VERSION=$(git describe --always) -t $IMGO . > $O/$kind.log 2>&1
status=$?
log "$kind: docker buildx build ended with $status after $(( $(date +%s) - began )) s; $IMGO: $(docker image inspect -f '{{.Id}} {{.Size}} {{json .Config.Entrypoint}}' $IMGO 2>&1 | cut -c1-140); the plugin in it: $(docker run --rm $IMGO python -c "import diffu_sglang_moss; from diffu_sglang_moss import norms; print(diffu_sglang_moss.__file__, norms.COMPILE_ONCE_ENV, 'default', norms.COMPILE_ONCE_DEFAULT)" 2>&1 | tail -n 1 | cut -c1-200)"
[ $status = 0 ] || { log "$kind FAILED: $(tail -n 5 $O/$kind.log | cut -c1-400 | tr '\n' ' ')"; exit 1; }

# ── V3: one server of the image, as a pod runs it ───────────────────────────────────────────────────────────────────
kind=image8_image
log "$kind: sglang serve in a container of $IMGO as a pod runs it (the plugin's default); card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
docker run -d --name diffu-sglang-one "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:$API $IMGO \
    sglang serve $COMMON --num-gpus 1 --host 0.0.0.0 --port $API --output-path "" --input-save-path "" > /dev/null 2>> $LOG
for _ in $(seq 120); do healthy && break; running diffu-sglang-one || break; sleep 5; done
if healthy; then
  draw $kind 3; docker logs diffu-sglang-one > $O/$kind.running.log 2>&1
  log "$kind: seconds a step: $(steps $O/$kind.running.log); a page's first step then all 28, seconds: $(firsts $O/$kind.running.log); kernels in its ~/.cache after 3 pages: $(docker exec diffu-sglang-one bash -c "find /tmp/.cache -type f \( -name '*.cubin' -o -name '*.so' \) | wc -l" 2>&1 | tr -d '\n'); the plugin said it compiles once: $(said $O/$kind.running.log 'compiled once') time(s); SGLang's gate gave up a fast path: $(said $O/$kind.running.log 'MOSSImage.*fast path') time(s)"
else log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
stop_all $kind

# ── F3: the manifest's own launchers ────────────────────────────────────────────────────────────────────────────────
kind=image8_manifest
$PY - "$O/$kind" > $O/$kind.extract.log 2>&1 <<'PY'
import re
import sys

import yaml

raw = open("deploy/sglang/disaggregated.yaml", encoding="utf-8").read()
text = raw.replace("<gpu node label>: <value>", "gpu: value")
text = re.sub(r"<[A-Za-z][A-Za-z0-9 .,-]*>", "x", text)  # the placeholders of a site
for doc in yaml.safe_load_all(text):
    if not doc or doc["kind"] != "StatefulSet":
        continue
    args = doc["spec"]["template"]["spec"]["containers"][0]["args"]
    assert args[:2] == ["/bin/bash", "-c"] and len(args) == 3, args[:2]
    launcher = args[2]
    missing = [line for line in launcher.split("\n") if line.strip() not in raw]
    assert not missing, f"not the file's text: {missing[:3]}"
    open(f"{sys.argv[1]}.{doc['metadata']['name']}.sh", "w", encoding="utf-8").write(launcher)
    print(doc["metadata"]["name"], len(launcher.split("\n")), "lines")
PY
FRONT_LAUNCHER=$(cat $O/$kind.diffu-sglang-front.sh 2>/dev/null); DENOISER_LAUNCHER=$(cat $O/$kind.diffu-sglang-denoiser.sh 2>/dev/null)
[ -n "$FRONT_LAUNCHER" ] && [ -n "$DENOISER_LAUNCHER" ] || { log "$kind FAILED: no launchers read out of the manifest: $(tail -n 3 $O/$kind.extract.log | tr '\n' ' ')"; exit 1; }
log "$kind: the launchers read out of deploy/sglang/disaggregated.yaml ($(tr '\n' ' ' < $O/$kind.extract.log)); the pods' names as network aliases ($FRONT_DNS, $DENOISER_DNS); card $(gpu)"
docker network create $NET > /dev/null 2>> $LOG
began=$(date +%s)
front_pod() {
  docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET --network-alias $FRONT_DNS "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:30000 \
      -e EXTRA_DENOISERS=1 -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$FRONT_LAUNCHER" > /dev/null 2>> $LOG
}
denoiser_pod() {
  docker run -d --name diffu-sglang-denoiser-0 --hostname diffu-sglang-denoiser-0 --network $NET --network-alias $DENOISER_DNS "${GPU[@]}" "${POD[@]}" \
      -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$DENOISER_LAUNCHER" > /dev/null 2>> $LOG
}
front_pod; denoiser_pod
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | tr '\n' ' '; }
up() { healthy && [ "$(registered | wc -w)" -ge 8 ]; }
for _ in $(seq 360); do up && break; running diffu-sglang-front-0 || break; sleep 1; done; sleep 10
if ! up; then log "$kind FAILED: not up: registered $(registered); front: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' '); denoiser: $(logs diffu-sglang-denoiser-0 | tail -n 4 | cut -c1-400 | tr '\n' ' ')"; exit 1; fi
log "$kind: up after $(( $(date +%s) - began - 10 )) s: $(registered); the head's list: $(logs diffu-sglang-front-0 | grep -o "denoiser: work=\[[^]]*\]" | head -n 1); card $(gpu)"

RAY=$O/image8_ray6; rm -rf $RAY; mkdir -p $RAY; head -n 6 $B/set40/jobs.jsonl > $RAY/run.jsonl
echo '{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}' > $RAY/draw.json
log "$kind: diffu-run, 6 pages, two actors; card $(gpu)"
began=$(date +%s)
# RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: under `uv run` Ray would package the working directory, which holds data/htr
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout 3000 uv run diffu-run --jobs $RAY/run.jsonl --out $RAY/out \
    --model $MM --draw-settings $RAY/draw.json --gpus 1 --actors-per-gpu 2 --sglang-url http://127.0.0.1:$API > $RAY/run.log 2>&1 \
  && log "$kind: diffu-run ended in $(( $(date +%s) - began )) s; card $(gpu)" || log "$kind FAILED: $(grep -v '^ *$' $RAY/run.log | tail -n 8 | cut -c1-600 | tr '\n' ' ')"
log "$kind: pages drawn by the front's denoiser $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'), by the other $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished'); the table: $(CUDA_VISIBLE_DEVICES= RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -I - <<PY 2>&1 | tail -n 9 | tr '\n' ';'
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
log "$kind: errors in the logs: front $(logs diffu-sglang-front-0 | grep -c -i 'traceback\|out of memory'), other $(logs diffu-sglang-denoiser-0 | grep -c -i 'traceback\|out of memory'), run $(grep -c -i 'traceback\|out of memory' $RAY/run.log); kernels compiled: front $(docker exec diffu-sglang-front-0 bash -c "find /tmp/.cache -type f \( -name '*.cubin' -o -name '*.so' \) | wc -l" 2>&1 | tr -d '\n'), other $(docker exec diffu-sglang-denoiser-0 bash -c "find /tmp/.cache -type f \( -name '*.cubin' -o -name '*.so' \) | wc -l" 2>&1 | tr -d '\n'); a fast path given up: front $(logs diffu-sglang-front-0 | grep -c 'MOSSImage.*fast path'), other $(logs diffu-sglang-denoiser-0 | grep -c 'MOSSImage.*fast path')"

# ── F4: a page in flight when the further denoiser dies, and the denoiser back ──────────────────────────────────────
kind=image8_denoiser_dies
other_started() { logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] started'; }
answered() { grep -c '^{"page' $O/$kind.log 2>/dev/null; }
before=$(other_started); rm -rf $O/$kind; : > $O/$kind.log
# pages one after the other, until the further denoiser has one (the head hands them out in turn)
timeout 900 $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$kind 2 > $O/$kind.log 2>&1 & bench=$!
for _ in $(seq 300); do [ "$(other_started)" -gt "$before" ] && break; kill -0 $bench 2>/dev/null || break; sleep 1; done
if [ "$(other_started)" -gt "$before" ]; then
  sleep 15; had=$(answered); began=$(date +%s)
  docker kill -s KILL diffu-sglang-denoiser-0 > /dev/null 2>&1
  for _ in $(seq 240); do [ "$(answered)" -gt "$had" ] && break; kill -0 $bench 2>/dev/null || break; sleep 1; done
  if [ "$(answered)" -gt "$had" ]; then
    log "$kind: the further denoiser killed 15 s into a page: the page's request was answered $(( $(date +%s) - began )) s later: $(grep '^{"page' $O/$kind.log | tail -n 1 | cut -c1-500)"
  else
    log "$kind: the further denoiser killed 15 s into a page: the page's request is NOT answered $(( $(date +%s) - began )) s later (the head's --disagg-timeout is 1200 s); the head since: $(logs diffu-sglang-front-0 | grep '^\[head\]' | grep -v 'it/s\]' | tail -n 3 | cut -c1-300 | tr '\n' ' ')"
  fi
else
  log "$kind: left out: the further denoiser was handed no page ($(seconds $O/$kind.log))"
fi
kill $bench 2>/dev/null; sleep 2
docker logs diffu-sglang-denoiser-0 > $O/$kind.diffu-sglang-denoiser-0.killed.log 2>&1; docker rm -f diffu-sglang-denoiser-0 > /dev/null 2>&1

kind=image8_denoiser_back
regs() { logs diffu-sglang-front-0 | grep -c 'registered RoleType\.DENOISER\[1\]'; }
before=$(regs); front_before=$(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'); began=$(date +%s)
denoiser_pod
for _ in $(seq 240); do [ "$(regs)" -gt "$before" ] && break; running diffu-sglang-denoiser-0 || break; sleep 1; done
log "$kind: the further denoiser started again, as Kubernetes starts its pod again: registrations of DENOISER[1] at the head $before before, $(regs) after $(( $(date +%s) - began )) s; the front kept running: $(running diffu-sglang-front-0 && echo yes || echo NO)"
sleep 5; draw $kind 2
log "$kind: pages finished since by the front's denoiser $(( $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished') - front_before )), by the other $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished')"

# both asked to stop, as a pod is (SIGTERM)
kind=image8_manifest
began=$(date +%s); docker stop -t 120 diffu-sglang-denoiser-0 > /dev/null 2>&1; d_code=$(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-denoiser-0 2>/dev/null); d_took=$(( $(date +%s) - began ))
began=$(date +%s); docker stop -t 120 diffu-sglang-front-0 > /dev/null 2>&1; f_code=$(docker inspect -f '{{.State.ExitCode}}' diffu-sglang-front-0 2>/dev/null); f_took=$(( $(date +%s) - began ))
log "$kind: asked to stop: the denoiser ended with $d_code after $d_took s, the front with $f_code after $f_took s ($(logs diffu-sglang-front-0 | grep '^\[front\]' | tail -n 1))"
stop_all $kind
