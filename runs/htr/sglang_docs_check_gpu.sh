#!/bin/bash
# 4 Dec (Gabriel: "Please go"): what SGLang's own docs and skills left untested on a GPU (docs/INFERENCE.md section 13,
# "SGLang's own docs and skills"; CURATION E75). GPU 2 only. The pool read is paused for it and started again at the
# end, whatever happened (about an hour). The environment is section 13's (guide_check, SGLang 0.5.23), on the host.
# The first run (08:55, this script as it then was) answered two things at once: with --strict-ports the
# one server did not start ("Scheduler[0] port 5555 is unavailable": its scheduler port is 5555 unless told, and
# another user's process listens there on this machine; without the option SGLang moves to a free port by itself),
# and SGLang's MOSS-Image DiT refuses --quantization ("MOSSImage DiT quantization is not implemented"). Hence here:
# A with --scheduler-port named, B with the same ConvRot INT8 op put on the DiT's projections by the plugin
# (DIFFU_SGLANG_DIT_PRECISION=convrot_int8, packages/sglang_moss precision.py), as its MXFP8 is.
#   A  docs_base: one server as the guide writes it, with --strict-ports true --enable-metrics true. Pages 0-3 of
#      set40: the bytes of 1 Dec (http3_sage_eager_a, pages 0-2)? Its seconds a page are the day's baseline. What do
#      /health, /liveness, /health_generate, /server_info, /model_info, /metrics answer, and what does the incident
#      skill's bundle script collect (.claude/skills/sglang-prod-incident-triage)? Then, with that server holding the
#      port: a second server asked for the same port with --strict-ports true (does it end, when, with what words?)
#      and without it (where does it go?).
#   B  sglang40_http_convrot_sage: the same server with DIFFU_SGLANG_DIT_PRECISION=convrot_int8. Four pages first: if they are
#      not faster than A's, it stops there (nothing to read back); otherwise all 40, read back by score_sglang.py
#      beside the reference (sglang40_seeded_bf16_stop10) and the bf16 SageAttention run over HTTP.
#   C  docs_disagg_strict: one of each role and a head (as guide_check_gpu.sh's guide_disagg_name), every process with
#      --strict-ports true, the head with --enable-metrics true. Two pages: the bytes of 1 Dec? The head's /metrics.
#      Then a further decoder asked for the decoder's scheduler port, with --strict-ports true and without.
#   D  docs_debug: the crash and hang recipe of SGLang's skills (debug-cuda-crash, debug-distributed-hang) on one
#      server: SGLANG_KERNEL_API_LOGLEVEL=3 with one log a process, and NVIDIA's user-triggered GPU core dump,
#      asked for in the middle of a page. Does the page still come out, with the bytes of 1 Dec? What does cuda-gdb
#      say of the dump? (py-spy was tried on the CPU the same day: INFERENCE.md.) Last, in case the dump upsets the card.
# ONLY="A B" runs those parts alone. HOLD=1 leaves the pool read paused at the end (for a part run again by hand;
# gpu_keeper.sh starts the pool read once no session named quant* is alive and GPU 2 is idle).
# Run: tmux new -d -s quant "bash runs/htr/sglang_docs_check_gpu.sh" (a session named quant*: gpu_keeper.sh then
# leaves GPU 2 alone). Never kill that session to stop it: its EXIT trap is what starts the pool read again, and it
# runs then too, but the servers of a part in the middle would be stopped under it. Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
ENV=/mnt/scratch/gabriel/envs/guide_check; B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out
M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above; REF=$O/http3_sage_eager_a; API=30087
SKILL=.claude/skills/sglang-prod-incident-triage/scripts
ONLY=${ONLY:-A B}
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss
export MC_FORCE_TCP=1 MOONCAKE_PROTOCOL=tcp CUDA_HOME=/usr/local/cuda-13.0
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
ONE=(--num-gpus 1 --host 127.0.0.1 --port $API --scheduler-port 30187 --output-path "" --input-save-path "")
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' "$1" | grep -v '^ *$'; }
healthy() { [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API/health" 2>/dev/null)" = 200 ]; }
servers=(); SERVER_ENV=()
serve() {  # serve LOGFILE ARGUMENT ...: one `sglang serve` in a process group of its own; its pid (the group's) in $last
  local out=$1; shift
  env "${SERVER_ENV[@]}" PATH="$CUDA_HOME/bin:$ENV/bin:$PATH" setsid "$ENV/bin/sglang" serve "$@" > "$out" 2>&1 &
  last=$!; servers+=("$last")
  for _ in $(seq 100); do alive "$last" && break; sleep 0.1; done  # its group exists only once setsid has run
}
alive() { kill -0 -- "-$1" 2>/dev/null; }
stop_group() {  # SIGTERM to a server's whole group, as Kubernetes stops a pod (a role of a split server does not end
  # on SIGINT: one waited 9 minutes on 4 Dec and ended 4 s after SIGTERM); SIGKILL, which would leave its GPU memory
  # charged to it for a while, only after 90 s
  alive "$1" || return 0
  kill -TERM -- "-$1" 2>/dev/null; for _ in $(seq 45); do alive "$1" || return 0; sleep 2; done
  log "a server's group $1 did not end 90 s after SIGTERM: SIGKILL"; kill -KILL -- "-$1" 2>/dev/null; sleep 5
}
stop_all() {
  for g in "${servers[@]}"; do kill -TERM -- "-$g" 2>/dev/null; done  # all asked at once, then each waited for
  for g in "${servers[@]}"; do stop_group "$g"; done; servers=()
  for _ in $(seq 30); do [ "$(gpu)" -lt 2000 ] && break; sleep 2; done
}
wait_health() {  # wait_health GROUP SECONDS
  for _ in $(seq "$2"); do healthy && return 0; alive "$1" || return 1; sleep 1; done; return 1
}
seconds() { grep '^{"page' "$1" | python3 -I -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"; }
median() {  # median LOG FIRST: the median seconds of the pages from FIRST on (the first pages also compile kernels)
  grep '^{"page' "$1" | python3 -I -c "
import json, statistics, sys
s = [r['seconds'] for r in map(json.loads, sys.stdin) if 'seconds' in r and r['page'] >= $2]
print(f'{statistics.median(s):.1f}' if s else '')"
}
same() { for k in $(seq 0 $(( $2 - 1 ))); do [ -e "$REF/page_$k.png" ] || { echo -n "- "; continue; }; cmp -s "$1/page_$k.png" "$REF/page_$k.png" && echo -n "yes " || echo -n "NO "; done; }
draw() {  # draw KIND PAGES [EXTRA FORM FIELDS AS JSON]: pages FIRST_PAGE (0) to PAGES-1 through the server on $API
  "$ENV/bin/python" runs/htr/moss_bench/sglang_http_bench.py "http://127.0.0.1:$API" $O/captured "$O/$1" "$2" ${3:+"$3"} >> "$O/$1.log" 2>&1
}
finish() {
  stop_all; pkill -TERM -u "$USER" -f "[s]glang serve --model-type diffusion --model-path $M" 2>/dev/null
  log "finished (docs check); GPU 2 $(gpu) MiB"
  [ "$paused" = 1 ] || return
  [ "${HOLD:-0}" = 1 ] && { log "the pool read is left paused (HOLD=1)"; return; }
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
}
paused=0; trap finish EXIT
[ -e "$REF/page_0.png" ] && [ -e "$ENV/bin/sglang" ] && [ -d "$M" ] || { log "docs check: the reference pages, the environment or the model is missing: not run"; exit 1; }
log "docs check (parts $ONLY): pausing the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
paused=1
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null
for _ in $(seq 90); do [ "$(gpu)" -lt 2000 ] && break; tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 2; done
[ "$(gpu)" -lt 2000 ] || { log "GPU 2 is not free after 3 minutes ($(gpu) MiB): not run"; exit 1; }
BASE=60.7  # seconds a page of the bf16 SageAttention server on 1 Dec, until part A has measured the day's

# taken KIND WHAT ARGUMENT ...: a server asked for a port that is taken; how and when it ends, or where it goes
taken() {
  local kind=$1 what=$2 began code; shift 2
  serve "$O/$kind.log" "$@"; local g=$last; began=$(date +%s)
  for _ in $(seq 300); do alive "$g" || break; grep -q -i "uvicorn running\|application startup complete\|Role [A-Z]* ready" "$O/$kind.log" 2>/dev/null && break; sleep 1; done
  if alive "$g"; then
    sleep 5
    log "$what: still alive after $(( $(date +%s) - began )) s; GPU 2 $(gpu) MiB; its lines about a port: $(clean "$O/$kind.log" | grep -i "port\|running on\|address already\|in use" | tail -n 6 | cut -c1-260 | tr '\n' ';'); it listens on: $(ss -ltnpH 2>/dev/null | grep -E "pid=($(pgrep -g "$g" | tr '\n' '|' | sed 's/|$//'))," | awk '{print $4}' | sort -u | tr '\n' ' ')"
    stop_group "$g"
  else
    wait "$g"; code=$?
    log "$what: ended by itself after $(( $(date +%s) - began )) s with $code; GPU 2 $(gpu) MiB; its last lines: $(clean "$O/$kind.log" | tail -n 4 | cut -c1-300 | tr '\n' ';')"
  fi
}

if [[ " $ONLY " == *" A "* ]]; then
  kind=docs_base; rm -rf "$O/$kind" "$O/$kind.log" "$O/$kind.endpoints" "$O/$kind.bundle"
  log "A $kind: one server, --strict-ports true --enable-metrics true, its scheduler port named (30187)"
  began=$(date +%s); serve "$O/$kind.server.log" $COMMON "${ONE[@]}" --strict-ports true --enable-metrics true; A=$last
  if wait_health "$A" 600; then
    log "A: /health answers after $(( $(date +%s) - began )) s; GPU 2 $(gpu) MiB"
    draw $kind 4
    m=$(median "$O/$kind.log" 1); [ -n "$m" ] && BASE=$m
    log "A: seconds $(seconds "$O/$kind.log") (median of pages 1 to 3: ${m:-none}); the files drawn on 1 Dec (pages 0-2): $(same "$O/$kind" 3); GPU 2 $(gpu) MiB"
    mkdir -p "$O/$kind.endpoints"
    for e in health liveness health_generate server_info model_info metrics v1/models start_profile v1/loads; do
      code=$(curl -s -m 10 -o "$O/$kind.endpoints/${e//\//_}" -w '%{http_code}' "http://127.0.0.1:$API/$e" 2>/dev/null)
      echo "/$e $code $(wc -c < "$O/$kind.endpoints/${e//\//_}") bytes"
    done > "$O/$kind.endpoints.txt"
    log "A: endpoints: $(tr '\n' ';' < "$O/$kind.endpoints.txt")"
    log "A: /metrics: $(grep -c '^sglang' "$O/$kind.endpoints/metrics") lines of sglang's; $(grep -E '^sglang:diffusion_(requests_total|num_queue_reqs|num_running_reqs|request_latency_seconds_(sum|count))' "$O/$kind.endpoints/metrics" | cut -c1-160 | tr '\n' ';')"
    python3 -I $SKILL/incident_artifact_tool.py collect-bundle --base-url "http://127.0.0.1:$API" --outdir "$O/$kind.bundle" > "$O/$kind.bundle.log" 2>&1
    python3 -I $SKILL/incident_artifact_tool.py summarize-bundle "$O/$kind.bundle" > "$O/$kind.bundle.summary.txt" 2>&1
    log "A: the incident skill's bundle: $(ls "$O/$kind.bundle" 2>/dev/null | tr '\n' ' '); its summary's first lines: $(head -n 12 "$O/$kind.bundle.summary.txt" | cut -c1-200 | tr '\n' ';')"
    taken $kind.strict_taken "A: a second server on the taken port $API with --strict-ports true" $COMMON "${ONE[@]}" --strict-ports true
    if [ "$(gpu)" -lt 55000 ]; then taken $kind.loose_taken "A: a second server on the taken port $API without --strict-ports" $COMMON "${ONE[@]}"
    else log "A: the second server without --strict-ports is not tried: GPU 2 holds $(gpu) MiB"; fi
    healthy && log "A: the first server still answers /health" || log "A: the first server does NOT answer /health after the second ones"
  else log "A FAILED: no server: $(clean "$O/$kind.server.log" | tail -n 6 | cut -c1-400 | tr '\n' ';')"; fi
  stop_all; log "A: stopped; GPU 2 $(gpu) MiB"
fi

if [[ " $ONLY " == *" B "* ]]; then
  kind=sglang40_http_convrot_sage; rm -rf "$O/$kind" "$O/$kind.log"
  log "B $kind: one server, DIFFU_SGLANG_DIT_PRECISION=convrot_int8 (SGLang's ConvRot INT8 op on the DiT's joint-block projections, by the plugin)"
  SERVER_ENV=(DIFFU_SGLANG_DIT_PRECISION=convrot_int8)
  began=$(date +%s); serve "$O/$kind.server.log" $COMMON "${ONE[@]}"; Bg=$last; SERVER_ENV=()
  if wait_health "$Bg" 1500; then
    log "B: /health answers after $(( $(date +%s) - began )) s; GPU 2 $(gpu) MiB; the server's lines about the quantization: $(clean "$O/$kind.server.log" | grep -i "convrot\|quantiz\|int8\|projection" | tail -n 5 | cut -c1-240 | tr '\n' ';')"
    draw $kind 4
    m=$(median "$O/$kind.log" 1)
    log "B: first four pages: seconds $(seconds "$O/$kind.log") (median of pages 1 to 3: ${m:-none}; the bf16 server's: $BASE); GPU 2 $(gpu) MiB; PSNR to the bf16 pages of 1 Dec (pages 0-2): $("$ENV/bin/python" -I - "$O/$kind" "$REF" <<'PY'
import sys

import numpy as np
from PIL import Image

out = []
for k in range(3):
    try:
        x = np.asarray(Image.open(f"{sys.argv[1]}/page_{k}.png").convert("L"), dtype=np.float32)
        y = np.asarray(Image.open(f"{sys.argv[2]}/page_{k}.png").convert("L"), dtype=np.float32)
    except OSError:
        out.append("none"); continue
    out.append(f"{10 * np.log10(255**2 / max(((x - y) ** 2).mean(), 1e-9)):.1f}")
print(" ".join(out))
PY
) dB"
    if [ -z "$m" ]; then log "B FAILED: no page drawn: $(tail -n 3 "$O/$kind.log" | cut -c1-400 | tr '\n' ';'); the server: $(clean "$O/$kind.server.log" | grep -i "error\|traceback" | tail -n 3 | cut -c1-300 | tr '\n' ';')"
    elif python3 -I -c "import sys; sys.exit(0 if $m >= 0.97 * $BASE else 1)"; then log "B: not faster than the bf16 server ($m s a page for $BASE): stopped at four pages, nothing to read back"
    else
      FIRST_PAGE=4 draw $kind 40
      log "B: all 40 pages: $(grep -c '"seconds"' "$O/$kind.log") drawn, $(grep -c '"error"' "$O/$kind.log") failed; median of pages 1 to 39: $(median "$O/$kind.log" 1) s (the bf16 server's today: $BASE); GPU 2 $(gpu) MiB"
    fi
  else log "B FAILED: no server after $(( $(date +%s) - began )) s: $(clean "$O/$kind.server.log" | grep -v "^ *File \|^ *\^" | tail -n 8 | cut -c1-400 | tr '\n' ';')"; fi
  stop_all; log "B: stopped; GPU 2 $(gpu) MiB"
  if [ "$(ls "$O/$kind"/page_*.jpg 2>/dev/null | wc -l)" = 40 ]; then
    cp "$O/scores40.json" "$O/scores40.before_convrot.json"
    SCORE_PAGES=40 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout 3000 uv run python runs/htr/moss_bench/score_sglang.py cuda "ours_R,sglang40_seeded_bf16_stop10,sglang40_http_bf16_sage_stop10,$kind" > "$O/scores40_convrot.log" 2>&1 \
      && log "B: read back: $(grep CER "$O/scores40_convrot.log" | tr -s ' ' | tr '\n' ';')" || log "B: the read-back FAILED: $(tail -n 4 "$O/scores40_convrot.log" | cut -c1-400 | tr '\n' ';')"
    # score_sglang.py writes only the runs it was asked for: the stored scores of the other runs are put back
    log "B: page by page: $(python3 -I - "$O" "$kind" <<'PY' | tr '\n' ';'
import json
import random
import sys
from statistics import fmean

out, kind = sys.argv[1:3]
before = json.loads(open(f"{out}/scores40.before_convrot.json", encoding="utf-8").read())
now = json.loads(open(f"{out}/scores40.json", encoding="utf-8").read())
merged = {**before, **now}
open(f"{out}/scores40.json", "w", encoding="utf-8").write(json.dumps(merged, indent=1))
if kind not in now:
    print("no score of the run")
    sys.exit()
rng = random.Random(0)
for name, against in ((kind, "sglang40_seeded_bf16_stop10"), (kind, "sglang40_http_bf16_sage_stop10"),
                      ("sglang40_stack_mxfp8_sage_stop10", "sglang40_seeded_bf16_stop10")):
    if name not in merged or against not in merged:
        continue
    d = [100 * (a - b) for a, b in zip(merged[name]["page_cers"], merged[against]["page_cers"], strict=True)]
    draws = sorted(fmean(rng.choices(d, k=len(d))) for _ in range(10000))
    print(f"{name} against {against}: {fmean(d):+.2f} points (95 % {draws[250]:+.2f} to {draws[9750]:+.2f}), "
          f"worse on {sum(x > 0.05 for x in d)} pages, better on {sum(x < -0.05 for x in d)}")
PY
)"
  fi
fi

if [[ " $ONLY " == *" C "* ]]; then
  kind=docs_disagg_strict; rm -rf "$O/$kind" "$O/$kind.log"; ok=1
  log "C $kind: one of each role and a head, every process with --strict-ports true, the head with --enable-metrics true"
  for r in "encoder|31110" "denoiser|31120" "decoder|31130"; do
    IFS='|' read -r role port <<< "$r"
    serve "$O/$kind.$role.log" $COMMON --disagg-role "$role" --disagg-instance-id 0 --disagg-server-addr tcp://127.0.0.1:31000 \
        --disagg-p2p-hostname localhost --scheduler-port "$port" --master-port $((port + 400)) --num-gpus 1 --base-gpu-id 0 --strict-ports true
    g=$last
    for _ in $(seq 360); do grep -q "Role ${role^^} ready" "$O/$kind.$role.log" 2>/dev/null && break; alive "$g" || break; sleep 1; done
    grep -q "Role ${role^^} ready" "$O/$kind.$role.log" 2>/dev/null || { ok=0; log "C FAILED: $role did not come up: $(clean "$O/$kind.$role.log" | tail -n 8 | cut -c1-500 | tr '\n' ';')"; break; }
  done
  if [ $ok = 1 ]; then
    serve "$O/$kind.head.log" $COMMON --disagg-role server --scheduler-port 31000 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" \
        --encoder-urls tcp://localhost:31110 --denoiser-urls tcp://localhost:31120 --decoder-urls tcp://localhost:31130 \
        --disagg-timeout 1200 --strict-ports true --enable-metrics true
    H=$last
    for _ in $(seq 240); do curl -s -m 2 "http://127.0.0.1:$API/v1/models" > /dev/null 2>&1 && break; alive "$H" || break; sleep 1; done
    sleep 10
    if curl -s -m 2 "http://127.0.0.1:$API/v1/models" > /dev/null 2>&1; then
      log "C: up; the head registered: $(clean "$O/$kind.head.log" | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | tr '\n' ' '); GPU 2 $(gpu) MiB"
      draw $kind 2
      log "C: seconds $(seconds "$O/$kind.log"); the files drawn on 1 Dec: $(same "$O/$kind" 2)"
      code=$(curl -s -m 10 -o "$O/$kind.metrics" -w '%{http_code}' "http://127.0.0.1:$API/metrics" 2>/dev/null)
      log "C: the head's /metrics: HTTP $code, $(grep -c '^sglang' "$O/$kind.metrics") lines of sglang's, roles named: $(grep -o 'role="[a-z_]*"' "$O/$kind.metrics" | sort | uniq -c | tr '\n' ' '); $(grep -E '^sglang:diffusion_(requests_total|request_latency_seconds_(sum|count))' "$O/$kind.metrics" | cut -c1-170 | tr '\n' ';')"
      taken $kind.decoder_strict "C: a further decoder on the decoder's scheduler port 31130 with --strict-ports true" $COMMON --disagg-role decoder --disagg-instance-id 9 --disagg-server-addr tcp://127.0.0.1:31000 \
          --disagg-p2p-hostname localhost --scheduler-port 31130 --master-port 31539 --num-gpus 1 --base-gpu-id 0 --strict-ports true
      taken $kind.decoder_loose "C: a further decoder on the decoder's scheduler port 31130 without --strict-ports" $COMMON --disagg-role decoder --disagg-instance-id 9 --disagg-server-addr tcp://127.0.0.1:31000 \
          --disagg-p2p-hostname localhost --scheduler-port 31130 --master-port 31539 --num-gpus 1 --base-gpu-id 0
    else log "C FAILED: the head does not answer: $(clean "$O/$kind.head.log" | tail -n 6 | cut -c1-500 | tr '\n' ';')"; fi
  fi
  stop_all; log "C: stopped; GPU 2 $(gpu) MiB"
fi

if [[ " $ONLY " == *" D "* ]]; then
  kind=docs_debug; CORE=$O/$kind.core; rm -rf "$O/$kind" "$O/$kind.log" "$CORE" "$O/$kind".kernel_*.log; mkdir -p "$CORE"
  log "D $kind: one server with SGLANG_KERNEL_API_LOGLEVEL=3 (a log a process) and NVIDIA's user-triggered GPU core dump armed"
  SERVER_ENV=(SGLANG_KERNEL_API_LOGLEVEL=3 "SGLANG_KERNEL_API_LOGDEST=$O/$kind.kernel_%i.log" CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1
              "CUDA_COREDUMP_PIPE=$CORE/pipe_%h_%p" "CUDA_COREDUMP_FILE=$CORE/core_%h_%p" CUDA_COREDUMP_SHOW_PROGRESS=1
              CUDA_COREDUMP_GENERATION_FLAGS=skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory)
  began=$(date +%s); serve "$O/$kind.server.log" $COMMON "${ONE[@]}"; D=$last; SERVER_ENV=()
  if wait_health "$D" 600; then
    log "D: /health answers after $(( $(date +%s) - began )) s; GPU 2 $(gpu) MiB; pipes: $(ls "$CORE" | tr '\n' ' ')"
    draw $kind 1
    log "D: page 0 with the kernel log on: seconds $(seconds "$O/$kind.log") (the plain server's page 0 today: $(grep -m1 '^{"page' "$O/docs_base.log" 2>/dev/null | python3 -I -c "import sys,json;print(json.loads(sys.stdin.read() or '{}').get('seconds'))")); the bytes of 1 Dec: $(same "$O/$kind" 1); kernel logs: $(for f in "$O/$kind".kernel_*.log; do [ -e "$f" ] && echo -n "$(basename "$f") $(du -h "$f" | cut -f1) $(grep -c 'SGLang Kernel API Call' "$f") calls; "; done)"
    log "D: the calls logged, by name: $(cat "$O/$kind".kernel_*.log 2>/dev/null | grep -o 'SGLang Kernel API Call: .*' | sed 's/SGLang Kernel API Call: //' | sort | uniq -c | sort -rn | head -n 12 | tr -s ' ' | tr '\n' ';')"
    # the core dump, asked for 25 s into page 1, of the process that holds the card
    FIRST_PAGE=1 draw $kind 2 & drawing=$!
    sleep 25
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 2); do
      pipe=$(ls "$CORE"/pipe_*_"$pid" 2>/dev/null | head -n 1)
      [ -n "$pipe" ] || { log "D: process $pid holds the card and has no pipe"; continue; }
      log "D: asking process $pid for a GPU core dump ($(basename "$pipe")); GPU 2 $(gpu) MiB"
      timeout 20 bash -c "dd if=/dev/zero bs=1M count=1 > '$pipe'" 2>/dev/null; log "D: the write to the pipe ended with $?"
    done
    wait $drawing
    for _ in $(seq 60); do a=$(du -sb "$CORE" | cut -f1); sleep 3; [ "$a" = "$(du -sb "$CORE" | cut -f1)" ] && break; done
    log "D: page 1, with the dump asked for in its middle: $(grep '^{"page": 1' "$O/$kind.log" | cut -c1-200); the bytes of 1 Dec: $(cmp -s "$O/$kind/page_1.png" "$REF/page_1.png" && echo yes || echo NO); the dump: $(ls -la "$CORE" | grep core_ | awk '{print $9, $5, "bytes"}' | tr '\n' ';'); /health: $(healthy && echo answers || echo "does NOT answer")"
    for core in "$CORE"/core_*; do
      [ -e "$core" ] || continue
      timeout 300 "$CUDA_HOME/bin/cuda-gdb" --batch -ex "target cudacore $core" -ex "info cuda kernels" > "$O/$kind.cudagdb.txt" 2>&1
      log "D: cuda-gdb on $(basename "$core"): $(grep -v '^ *$' "$O/$kind.cudagdb.txt" | grep -i "focus\|^#0\|kernel\|error\|warning" | head -n 8 | cut -c1-260 | tr '\n' ';')"
      rm -f "$core"
    done
  else log "D FAILED: no server: $(clean "$O/$kind.server.log" | tail -n 6 | cut -c1-400 | tr '\n' ';')"; fi
  stop_all; log "D: stopped; GPU 2 $(gpu) MiB"
fi
