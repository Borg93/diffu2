#!/bin/bash
# 3 Dec: the GPU half of the guide check (guide_check.sh built the environment from docs/INFERENCE.md's own block):
# the guide's server commands (section 13) run with that fresh environment on GPU 2, pages 0-2 of set40 with their own
# noise seeds through POST /v1/images/edits, each PNG set beside the one drawn on 1 Dec by the environment the
# measurements ran in (http3_sage_eager_a: SageAttention without compile draws the same bytes every run).
#   A  "One server on one GPU", as written.
#   B  "Disaggregated", one of each role, every role told an address of this machine that is not loopback
#      (--disagg-p2p-hostname 172.17.0.1, the Docker bridge's: reached from this machine alone, so the head's HTTP port
#      is not opened on the office network), the head's lists and --host the same address. Found 3 Dec: a role registers
#      as tcp://<--disagg-p2p-hostname>:<port>, 127.0.0.1 by default, and the head drops what is not in its lists, so
#      roles on several machines need the option; every run before this one was on 127.0.0.1.
#   C  The same with a name in place of the address (--disagg-p2p-hostname localhost, the head's lists
#      tcp://localhost:...): does Mooncake take a name? Kubernetes' manifests (deploy/sglang) give each role its DNS name.
# The guide's commands set no OMP_NUM_THREADS, and neither does this. Waits for the Kumo calibration read (it reads
# through the pool read's server) and for the CPU half, pauses the pool read, starts it again at the end.
# Run: tmux new -d -s quant "bash runs/htr/guide_check_gpu.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
ENV=/mnt/scratch/gabriel/envs/guide_check; B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out
M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above; REF=$O/http3_sage_eager_a; API=30087
until grep -q "finished (guide check, CPU half)" $LOG 2>/dev/null; do sleep 20; done
until grep -q "finished (kumo calibration read" runs/htr/kumo_calibration_read.log 2>/dev/null || ! tmux has-session -t =kumo 2>/dev/null; do sleep 20; done
log "GPU half: pausing the pool read: pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss
export MC_FORCE_TCP=1 MOONCAKE_PROTOCOL=tcp
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' "$1" | grep -v '^ *$'; }
stop_all() {
  for pid in $pids; do kill -INT $pid 2>/dev/null; done
  for _ in $(seq 30); do alive=0; for pid in $pids; do kill -0 $pid 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 2; done
  for pid in $pids; do kill -TERM $pid 2>/dev/null; done; sleep 5
  pkill -TERM -u "$USER" -f "[s]glang serve --model-type diffusion" 2>/dev/null; sleep 10
}
same() { for k in $(seq 0 $(( $2 - 1 ))); do cmp -s $1/page_$k.png $REF/page_$k.png && echo -n "yes " || echo -n "NO "; done; }
draw() {  # draw KIND URL PAGES
  $ENV/bin/python runs/htr/moss_bench/sglang_http_bench.py $2 $O/captured $O/$1 $3 > $O/$1.log 2>&1
  log "$1: seconds $(grep '^{"page' $O/$1.log | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"); the files drawn on 1 Dec: $(same $O/$1 $3)"
}

# A: one server, as the guide writes it
kind=guide_one_server; log "A $kind: sglang serve (the fresh environment)"
sglang serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" > $O/$kind.server.log 2>&1 & pids=$!
for _ in $(seq 120); do curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1 && break; kill -0 $pids 2>/dev/null || break; sleep 5; done
if curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1; then log "A: /health answers; GPU 2 $(gpu)"; draw $kind http://127.0.0.1:$API 3
else log "A FAILED: no server: $(clean $O/$kind.server.log | tail -n 6 | cut -c1-400)"; fi
stop_all; log "A: stopped; GPU 2 $(gpu)"

# B and C: disaggregated, one of each role; ADDR is where the head listens, NAME what each role calls itself
for row in "guide_disagg_address|172.17.0.1|172.17.0.1|2" "guide_disagg_name|127.0.0.1|localhost|1"; do
  IFS='|' read -r kind ADDR NAME pages <<< "$row"; pids=; ok=1
  log "$kind: the roles call themselves $NAME; the head listens on $ADDR"
  for r in "encoder|31110" "denoiser|31120" "decoder|31130"; do
    IFS='|' read -r role port <<< "$r"
    sglang serve $COMMON --disagg-role $role --disagg-instance-id 0 --disagg-server-addr tcp://$ADDR:31000 \
        --disagg-p2p-hostname $NAME --scheduler-port $port --master-port $((port + 400)) --num-gpus 1 --base-gpu-id 0 > $O/$kind.$role.log 2>&1 &
    pid=$!; pids="$pids $pid"
    for _ in $(seq 72); do grep -q "Role ${role^^} ready" $O/$kind.$role.log 2>/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
    grep -q "Role ${role^^} ready" $O/$kind.$role.log 2>/dev/null || { ok=0; log "$kind FAILED: $role did not come up: $(clean $O/$kind.$role.log | tail -n 8 | cut -c1-500)"; break; }
    log "$kind: $role ready ($(clean $O/$kind.$role.log | grep -o 'P2P: hostname=[^,]*' | tail -n 1)); GPU 2 $(gpu)"
  done
  if [ $ok = 1 ]; then
    sglang serve $COMMON --disagg-role server --scheduler-port 31000 --host $ADDR --port $API --output-path "" \
        --encoder-urls "tcp://$NAME:31110" --denoiser-urls "tcp://$NAME:31120" --decoder-urls "tcp://$NAME:31130" \
        --disagg-timeout 1200 > $O/$kind.head.log 2>&1 &
    pid=$!; pids="$pids $pid"
    for _ in $(seq 48); do curl -s -m 2 http://$ADDR:$API/v1/models > /dev/null 2>&1 && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
    sleep 10
    log "$kind: the head registered: $(clean $O/$kind.head.log | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\] work_endpoint=[^ ]* session=[^ ]*' | tr '\n' ';'); dropped: $(clean $O/$kind.head.log | grep -c 'dropping registration')"
    if curl -s -m 2 http://$ADDR:$API/v1/models > /dev/null 2>&1; then draw $kind http://$ADDR:$API $pages
    else log "$kind FAILED: the head does not answer: $(clean $O/$kind.head.log | tail -n 6 | cut -c1-500)"; fi
    for role in encoder denoiser decoder; do
      n=$(clean $O/$kind.$role.log | grep -c -i "error\|traceback"); [ "$n" -gt 0 ] && log "$kind: $role's log has $n error lines; the last: $(clean $O/$kind.$role.log | grep -i 'error\|traceback' | tail -n 2 | cut -c1-300 | tr '\n' ' ')"
    done
  fi
  stop_all; log "$kind: stopped; GPU 2 $(gpu)"
done
log "finished (guide check, GPU half)"
[ "${RESTART:-1}" = 1 ] || { log "the pool read is left paused for the next check (RESTART=0)"; exit 0; }
sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
