#!/usr/bin/env bash
# ConvRot INT8 against bf16 on more pages than set40's 40 (4 Dec, E75), on GPU 1 while its owner's job is away (the
# user's word of 4 Dec; GPU 2 keeps reading the pools). The 40 captured pages drawn twice more, each from another noise
# seed (1001, 2002: one seed for the whole set, where set40's own runs use a seed a page), by the bf16 server and by
# the ConvRot one: 80 more pairs, read back by score_sglang.py. The bf16 server runs with SGLang's crash-time GPU core
# dump switch on (SGLANG_CUDA_COREDUMP=1), which is thereby tried with the whole server: its first three pages, from
# set40's own seeds, are compared with the bytes of 1 Dec.
# It stops by itself when a process of another user appears on GPU 1.
# Run: tmux new -d -s gpu1conv "bash runs/htr/sglang_convrot_more.sh"
set -uo pipefail
cd "$(dirname "$0")/../.."
GPU=1
ENV=/mnt/scratch/gabriel/envs/guide_check
O=/mnt/scratch/gabriel/moss_bench/set40/out
M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above
REF=$O/http3_sage_eager_a
API=30287
LOG=runs/htr/guide_check.log
SEEDS=${SEEDS:-1001 2002}
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU; }
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
others() {  # processes on GPU 1 that are not ours
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$(id -u)" ] || echo "$pid"
  done
}
server=
stop_server() {
  [ -n "$server" ] || return 0
  kill -TERM -- "-$server" 2>/dev/null
  for _ in $(seq 60); do kill -0 -- "-$server" 2>/dev/null || break; sleep 2; done
  kill -0 -- "-$server" 2>/dev/null && { log "more: the server did not end 120 s after SIGTERM: SIGKILL"; kill -KILL -- "-$server" 2>/dev/null; sleep 5; }
  server=
}
finish() { stop_server; log "more: finished; GPU $GPU $(gpu) MiB"; }
trap finish EXIT
serve() {  # serve LOGFILE [VARIABLE=VALUE ...]: the one server of section 13 on GPU 1
  local logfile=$1; shift
  env "$@" CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss CUDA_HOME=/usr/local/cuda-13.0 PATH="/usr/local/cuda-13.0/bin:$ENV/bin:$PATH" \
    setsid sglang serve --model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn \
    --component-attention-backends text_encoder=torch_sdpa --warmup-mode off --num-gpus 1 --host 127.0.0.1 --port $API \
    --scheduler-port 30387 --strict-ports true --output-path "" --input-save-path "" > "$logfile" 2>&1 &
  server=$!
  for _ in $(seq 150); do
    curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$API/health" && return 0
    kill -0 "$server" 2>/dev/null || break; sleep 2
  done
  log "more: no server: $(tail -n 3 "$logfile" | cut -c1-300 | tr '\n' ';')"; return 1
}
draw() {
  [ -e "$O/$1.log" ] && mv "$O/$1.log" "$O/$1.log.$(date +%s)"  # an earlier try's lines are not counted
  # draw RUN PAGES [FORM-JSON]: the pages not drawn yet, in the foreground; ends early if GPU 1's owner comes back
  local run=$1 pages=$2 extra=${3:-}
  $ENV/bin/python -I runs/htr/moss_bench/sglang_http_bench.py "http://127.0.0.1:$API" "$O/captured" "$O/$run" "$pages" ${extra:+"$extra"} >> "$O/$run.log" 2>&1 &
  local bench=$!
  while kill -0 $bench 2>/dev/null; do
    if [ -n "$(others)" ]; then log "more: another user's process is on GPU $GPU: stopping"; kill $bench 2>/dev/null; exit 3; fi
    sleep 20
  done
  log "more: $run: $(grep -c '"seconds"' "$O/$run.log") pages, $(grep -c '"error"' "$O/$run.log") failed, median $(python3 -I -c "
import json, statistics, sys
s = [json.loads(l)['seconds'] for l in open(sys.argv[1]).read().split('\n') if '\"seconds\"' in l]
print(round(statistics.median(s[1:]), 1) if len(s) > 1 else None)" "$O/$run.log") s a page; GPU $GPU $(gpu) MiB"
}

[ -z "$(others)" ] && [ "$(gpu)" -lt 2000 ] || { log "more: GPU $GPU is in use ($(gpu) MiB): not started"; trap - EXIT; exit 2; }
log "more: ConvRot INT8 against bf16 on 80 more pairs (seeds $SEEDS), on GPU $GPU"

CORE=$O/more_coredumps; mkdir -p "$CORE"
serve "$O/more_bf16.server.log" SGLANG_CUDA_COREDUMP=1 "SGLANG_CUDA_COREDUMP_DIR=$CORE" || exit 1
draw more_coredump_check 3
same=; for k in 0 1 2; do cmp -s "$O/more_coredump_check/page_$k.png" "$REF/page_$k.png" && same+="yes " || same+="NO "; done
log "more: bf16 server with SGLANG_CUDA_COREDUMP=1 on GPU $GPU: the bytes of 1 Dec (GPU 2): $same; its lines: $(grep -i "coredump" "$O/more_bf16.server.log" | head -n 3 | cut -c1-200 | tr '\n' ';'); dumps: $(ls "$CORE" | wc -l)"
for seed in $SEEDS; do draw "sglang40_s${seed}_bf16_sage" 40 "{\"seed\": $seed}"; done
stop_server

serve "$O/more_convrot.server.log" DIFFU_SGLANG_DIT_PRECISION=convrot_int8 || exit 1
for seed in $SEEDS; do draw "sglang40_s${seed}_convrot_sage" 40 "{\"seed\": $seed}"; done
stop_server

runs=; for seed in $SEEDS; do runs+=",sglang40_s${seed}_bf16_sage,sglang40_s${seed}_convrot_sage"; done
cp "$O/scores40.json" "$O/scores40.before_more.json"
CUDA_VISIBLE_DEVICES=$GPU SCORE_PAGES=40 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout 6000 uv run python runs/htr/moss_bench/score_sglang.py cuda "ours_R,sglang40_seeded_bf16_stop10${runs}" > "$O/scores40_more.log" 2>&1 \
  && log "more: read back: $(grep CER "$O/scores40_more.log" | tr -s ' ' | tr '\n' ';')" || log "more: the read-back FAILED: $(tail -n 4 "$O/scores40_more.log" | cut -c1-400 | tr '\n' ';')"
cp "$O/scores40.json" "$O/scores40.more.json"
