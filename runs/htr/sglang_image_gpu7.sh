#!/bin/bash
# 3 Dec, after sglang_image_gpu6.sh. What the fifth and sixth checks found, read step by step in the servers' logs:
# the 4 % a "cold" server lost was NOT a slower server. Every step but a page's first takes the same time (2.10 s);
# a page's FIRST step took 3.0 to 3.3 s where it takes 1.25 s. SGLang's MOSS-Image DiT runs its RMSNorms through
# three fused Triton kernels (rmsnorm_cast_before_weight_bitexact.py: the number of rows M is a tl.constexpr), so
# they are compiled anew for every number of tokens: a page whose prompt length or size the kernel cache has not
# seen compiles 7 kernels in its first step, about 2 s. The sixth check's image, shipping the kernels of pages 0 and
# 1, drew those in 60.1 and 60.3 s and page 2 (another size) in 63.6 s, its cache 26 kernels before and 33 after.
# Every benchmark until now drew the same 40 pages again and again, so their kernels were always there: 60.4 s a
# page is the time of a page seen before. A labelled run draws pages of ever new prompt lengths.
# The kernels are bit-exact fast paths over arithmetic SGLang also has in torch, each behind a gate that can be
# disabled; the plugin now does that when DIFFU_SGLANG_FUSED_NORMS=0 (packages/sglang_moss, norms.py). Here:
#
#   X1  the norms in torch (DIFFU_SGLANG_FUSED_NORMS=0), an EMPTY kernel cache, 3 pages: the first page (what is
#       still compiled once a server: the two nvcc kernels and the Triton ones that do not depend on a page's size),
#       the steady seconds a step, page 2's first step (a new size: nothing to compile?), the bytes (the same?).
#   X2  SGLang's kernels (=1), the fifth check's cache that holds pages 0 and 1: 2 pages, the same quarter of an hour
#       and card state as X1, for the steady seconds a step.
#   then the image built from the working tree (the plugin with the switch; the kernel shipping of the sixth check
#   taken out again), and
#   V2  one server of it as a pod runs it, DIFFU_SGLANG_FUSED_NORMS set to the one that draws a page not seen before
#       faster: 3 pages.
#
# Pauses the pool read and the no-label read, starts both again at its end, whatever happened.
# Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu7.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMGN=diffu-sglang:norms
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above
API=30087; CK=/home/gabriel/.cache/diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
GPU=(--gpus device=2)
gpu() { nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.current.graphics --format=csv,noheader -i 2 | tr -d '\n'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API$1" 2>/dev/null; }
healthy() { [ "$(code /health)" = 200 ]; }
same() { for k in $(seq 0 $(( $2 - 1 ))); do r=$REF/page_$k.png; [ -f $r ] || r=$O/image2_disagg_pod/page_$k.png; [ -f $1/page_$k.png ] || { echo -n "none "; continue; }; cmp -s $1/page_$k.png $r && echo -n "yes " || echo -n "NO "; done; }
seconds() { grep '^{"page' "$1" 2>/dev/null | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"; }
draw() {  # draw KIND PAGES
  rm -rf $O/$1; $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(seconds $O/$1.log); the files drawn on 1 Dec: $(same $O/$1 $2); card $(gpu)"
}
steps() { clean < "$1" | grep -o 'average time per step: [0-9.]*' | sed 's/.*: //' | tr '\n' ' '; }
# of each page's progress bar: the seconds of its first step, and of its other 27 together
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
    elif first is not None: out.append(f'{first} s then {secs(m.group(2))} s in all'); first = None
print('; '.join(out))"; }
kernels() { find "$1" -type f \( -name '*.cubin' -o -name '*.so' \) 2>/dev/null | wc -l; }
host_pid=
stop_host() {
  [ -n "$host_pid" ] || return 0
  kill -INT $host_pid 2>/dev/null; for _ in $(seq 30); do kill -0 $host_pid 2>/dev/null || break; sleep 2; done; kill -TERM $host_pid 2>/dev/null
  pkill -TERM -u "$USER" -f "[s]erve --model-type diffusion --model-path $M" 2>/dev/null; sleep 10; host_pid=
}
stop_one() { docker inspect diffu-sglang-one > /dev/null 2>&1 || return 0; docker logs diffu-sglang-one > "$O/$1.diffu-sglang-one.log" 2>&1; docker stop -t 60 diffu-sglang-one > /dev/null 2>&1; docker rm -f diffu-sglang-one > /dev/null 2>&1; sleep 10; }
finish() {
  stop_host; stop_one image7_last
  log "finished (the image's seventh GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

[ "$(kernels $CK/home)" -gt 0 ] || { log "seventh image check left out: the fifth check's kernel folder is not there ($CK/home)"; trap - EXIT; exit 1; }
log "seventh image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
docker rm -f diffu-sglang-one > /dev/null 2>&1

host() {  # host KIND HOME FUSED PAGES: the host's environment (the plugin as the working tree has it)
  local kind=$1 home=$2 fused=$3 pages=$4
  log "$kind: on the host, DIFFU_SGLANG_FUSED_NORMS=$fused, HOME=$home holding $(kernels $home) compiled kernels; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
  mkdir -p $O/$kind.cwd
  ( cd $O/$kind.cwd && exec env -u XDG_CACHE_HOME HOME=$home DIFFU_SGLANG_FUSED_NORMS=$fused CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH \
      $ENV/bin/sglang serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" > $O/$kind.server.log 2>&1 ) & host_pid=$!
  for _ in $(seq 120); do healthy && break; kill -0 $host_pid 2>/dev/null || break; sleep 5; done
  if healthy; then draw $kind $pages
    log "$kind: seconds a step: $(steps $O/$kind.server.log); a page's first step, then all 28: $(firsts $O/$kind.server.log); HOME now holds $(kernels $home) compiled kernels; the plugin says: $(clean < $O/$kind.server.log | grep -c 'fused norm kernels left out') time(s) that the norms run in torch"
  else log "$kind FAILED: no server: $(clean < $O/$kind.server.log | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
  stop_host
}
rm -rf $CK/home_torch; mkdir -p $CK/home_torch
host image7_torch_norms_cold $CK/home_torch 0 3
host image7_fused_norms_warm $CK/home 1 2

# a page not seen before, in each: SGLang's kernels compile for it (the sixth check: page 2 in 63.63 s where 61.05 s
# once its kernels are there); the torch norms are X1's page 2
torch_new=$(seconds $O/image7_torch_norms_cold.log | python3 -c "import ast,sys; v=ast.literal_eval(sys.stdin.read() or '[]'); print(v[2] if len(v) > 2 and isinstance(v[2], float) else '')")
if [ -n "$torch_new" ] && python3 -c "import sys; sys.exit(0 if float('$torch_new') < 63.63 else 1)"; then FUSED=0; else FUSED=1; fi
log "image7: a page of a size not seen before: the torch norms ${torch_new:-no page} s, SGLang's kernels 63.63 s (sixth check); the image is checked with DIFFU_SGLANG_FUSED_NORMS=$FUSED"

kind=image7_build; began=$(date +%s)
docker buildx build -f .docker/sglang.dockerfile --platform linux/amd64 --build-arg BUILD_DATE=$(date -u +%FT%TZ) --build-arg VCS_REF=$(git rev-parse HEAD) \
    --build-arg VERSION=$(git describe --always) -t $IMGN . > $O/$kind.log 2>&1
status=$?
log "$kind: docker buildx build ended with $status after $(( $(date +%s) - began )) s; $IMGN: $(docker image inspect -f '{{.Id}} {{.Size}} {{json .Config.Entrypoint}}' $IMGN 2>&1 | cut -c1-140); the plugin in it: $(docker run --rm $IMGN python -c "from diffu_sglang_moss import norms; print(norms.FUSED_NORMS_ENV, 'default', norms.FUSED_NORMS_DEFAULT)" 2>&1 | tail -n 1 | cut -c1-200)"
[ $status = 0 ] || { log "$kind FAILED: $(tail -n 5 $O/$kind.log | cut -c1-400 | tr '\n' ' ')"; exit 1; }

kind=image7_image
log "$kind: sglang serve in a container of $IMGN as a pod runs it, DIFFU_SGLANG_FUSED_NORMS=$FUSED; card $(gpu); load $(cut -d' ' -f1 /proc/loadavg)"
docker run -d --name diffu-sglang-one "${GPU[@]}" "${POD[@]}" -e DIFFU_SGLANG_FUSED_NORMS=$FUSED -p 127.0.0.1:$API:$API $IMGN \
    sglang serve $COMMON --num-gpus 1 --host 0.0.0.0 --port $API --output-path "" --input-save-path "" > /dev/null 2>> $LOG
for _ in $(seq 120); do healthy && break; running diffu-sglang-one || break; sleep 5; done
if healthy; then
  draw $kind 3; docker logs diffu-sglang-one > $O/$kind.running.log 2>&1
  log "$kind: seconds a step: $(steps $O/$kind.running.log); a page's first step, then all 28: $(firsts $O/$kind.running.log); kernels in its ~/.cache after 3 pages of two sizes: $(docker exec diffu-sglang-one bash -c "find /tmp/.cache -type f \( -name '*.cubin' -o -name '*.so' \) | wc -l" 2>&1 | tr -d '\n'); the plugin says: $(clean < $O/$kind.running.log | grep -c 'fused norm kernels left out') time(s) that the norms run in torch"
else log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 6 | cut -c1-500 | tr '\n' ' ')"; fi
stop_one $kind
