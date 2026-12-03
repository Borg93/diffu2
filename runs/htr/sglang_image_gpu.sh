#!/bin/bash
# 3 Dec: the SGLang image (diffu-sglang:dev, .docker/sglang.dockerfile, built by sglang_image_build.sh) on GPU 2, run
# as deploy/sglang's pods run it: the image's user (UID 10001), a read-only root, no capability, /tmp a tmpfs that
# allows execution (SGLang compiles its two kernels there), the model folders mounted read-only.
#   D  One server in one container (server.yaml's command): pages 0-2 of set40 with their own noise seeds through
#      POST /v1/images/edits, each PNG set beside the one drawn on 1 Dec (http3_sage_eager_a), byte for byte.
#   E  Disaggregated as disaggregated.yaml: five containers on a Docker network of their own, each with its own
#      address and name: one encoder, TWO denoisers, one decoder, each given GPU 2 and told its own name as
#      --disagg-p2p-hostname, with its ordinal as --disagg-instance-id; and the head WITHOUT a GPU, its lists built
#      from the same names. All five started at once, as Kubernetes starts them (the guide starts them one by one).
#      What it answers: does a name work between machines (Mooncake, the registration), does the head start
#      without the driver's libraries, does the start order matter. 4 pages (two a denoiser) against the 1 Dec files.
#   E2 Only if E does not come up: the guide's order (each role once the one before is ready, the head last).
# The model folder is mounted at the path it has on this machine: its links are absolute (diffu-moss-export-hf writes
# them so), and a folder exported at /models in a pod is mounted at /models. Ports are published on 127.0.0.1 alone.
# Runs after guide_check_gpu.sh in the same tmux session (the pool read stays paused between the two) and starts the
# pool read again when it ends, whatever happened. Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMG=diffu-sglang:dev; B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; API=30087; NET=diffu-sglang-check
PY=/mnt/scratch/gabriel/envs/guide_check/bin/python  # the client's Python (the environment the guide's block built)
ALL="diffu-sglang-one diffu-sglang-head-0 diffu-sglang-encoder-0 diffu-sglang-denoiser-0 diffu-sglang-denoiser-1 diffu-sglang-decoder-0"
COMMON="--model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
same() { for k in $(seq 0 $(( $2 - 1 ))); do cmp -s $1/page_$k.png $REF/page_$k.png && echo -n "yes " || echo -n "NO "; done; }
draw() {  # draw KIND PAGES
  $PY runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$1 $2 > $O/$1.log 2>&1
  log "$1: seconds $(grep '^{"page' $O/$1.log | python3 -c "import sys,json;print([json.loads(l).get('seconds', json.loads(l).get('error')) for l in sys.stdin])"); the files drawn on 1 Dec: $(same $O/$1 $2)"
}
stop_all() {  # the containers' logs kept, then each stopped as Kubernetes stops a pod (SIGTERM, then SIGKILL) and removed
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
finish() {
  stop_all image_last
  log "finished (the image's GPU check); GPU 2 $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
}
trap finish EXIT

for _ in $(seq 180); do tmux has-session -t =image 2>/dev/null || break; sleep 10; done
last=$(grep -E "^\[2026.*(BUILD FAILED|finished \(image build\))" runs/htr/sglang_image_build.log | tail -n 1)
case "$last" in *"finished (image build)"*) ;; *) log "the image's GPU check is left out: no image ($(echo "$last" | cut -c1-120))"; exit 1;; esac
docker image inspect $IMG > /dev/null 2>&1 || { log "the image's GPU check is left out: $IMG is not in Docker's store"; exit 1; }
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1

# how this Docker hands a container a GPU: the --gpus option (the NVIDIA container toolkit's hook) or a CDI device
GPU=()
if docker run --rm --gpus device=2 "${POD[@]}" $IMG nvidia-smi -L > $O/image_gpu_probe.log 2>&1; then GPU=(--gpus device=2)
elif docker run --rm --device nvidia.com/gpu=2 "${POD[@]}" $IMG nvidia-smi -L > $O/image_gpu_probe.log 2>&1; then GPU=(--device nvidia.com/gpu=2); fi
[ ${#GPU[@]} -gt 0 ] || { log "the image's GPU check is left out: no container got GPU 2: $(tail -n 3 $O/image_gpu_probe.log | cut -c1-300)"; exit 1; }
log "the image $(docker image inspect $IMG --format '{{.Id}}' | cut -c8-19) on GPU 2 (${GPU[*]}): $(head -n 1 $O/image_gpu_probe.log | cut -c1-90)"
log "in a container with the GPU, as UID 10001 under a read-only root: $(docker run --rm "${GPU[@]}" "${POD[@]}" $IMG python -c 'import torch; from mooncake.engine import TransferEngine; print("Mooncake imports; torch", torch.__version__, "sees", torch.cuda.device_count(), "GPU,", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))' 2>&1 | tail -n 1 | cut -c1-200)"

# D: one server in one container
kind=image_one_server; log "D $kind: sglang serve in a container"
docker run -d --name diffu-sglang-one "${GPU[@]}" "${POD[@]}" -p 127.0.0.1:$API:$API $IMG \
    sglang serve $COMMON --num-gpus 1 --host 0.0.0.0 --port $API --output-path "" > /dev/null 2>> $LOG
began=$(date +%s)
for _ in $(seq 120); do curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1 && break; running diffu-sglang-one || break; sleep 5; done
if curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1; then
  log "D: /health answers after $(( $(date +%s) - began )) s; GPU 2 $(gpu)"; draw $kind 3
  log "D: the kernels compiled in the container: $(docker exec diffu-sglang-one bash -c 'find /tmp/.cache/sglang -name "*.so" 2>/dev/null | sed "s|.*/||" | tr "\n" " "; echo "; /tmp holds"; du -sh /tmp 2>/dev/null | cut -f1' | tr '\n' ' ' | cut -c1-300); errors in its log: $(logs diffu-sglang-one | grep -c -i 'traceback\|read-only file system\|permission denied')"
else log "D FAILED: no server: $(logs diffu-sglang-one | tail -n 8 | cut -c1-600)"; fi
stop_all $kind; log "D: stopped; GPU 2 $(gpu)"

# E: disaggregated, five containers. role NAME ROLE PORT: one working role, told its own name
role() {
  docker run -d --name $1 --hostname $1 --network $NET "${GPU[@]}" "${POD[@]}" $IMG \
      sglang serve $COMMON --disagg-role $2 --disagg-instance-id "${1##*-}" --disagg-server-addr tcp://diffu-sglang-head-0:31000 \
      --disagg-p2p-hostname $1 --scheduler-port $3 --master-port $(( $3 + 400 )) --num-gpus 1 --base-gpu-id 0 --log-level info > /dev/null 2>> $LOG
}
head() {
  docker run -d --name diffu-sglang-head-0 --hostname diffu-sglang-head-0 --network $NET "${POD[@]}" -p 127.0.0.1:$API:$API $IMG \
      sglang serve $COMMON --disagg-role server --scheduler-port 31000 --host 0.0.0.0 --port $API --output-path "" \
      --encoder-urls "tcp://diffu-sglang-encoder-0:31110" --denoiser-urls "tcp://diffu-sglang-denoiser-0:31120;tcp://diffu-sglang-denoiser-1:31120" \
      --decoder-urls "tcp://diffu-sglang-decoder-0:31130" --disagg-timeout 1200 --log-level info > /dev/null 2>> $LOG
}
ROLES="diffu-sglang-encoder-0|encoder|31110 diffu-sglang-denoiser-0|denoiser|31120 diffu-sglang-denoiser-1|denoiser|31120 diffu-sglang-decoder-0|decoder|31130"
ready() { logs $1 | grep -q "Role ${2^^} ready"; }
registered() { logs diffu-sglang-head-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\] work_endpoint=[^ ]*' | sort -u; }
report() {  # report KIND: what the head registered, each role's P2P name and errors, then the pages
  log "$1: the head registered: $(registered | tr '\n' ';'); dropped: $(logs diffu-sglang-head-0 | grep -c 'dropping registration'); the head's container has $(docker exec diffu-sglang-head-0 bash -c 'ls /dev/nvidia* 2>/dev/null | wc -l') NVIDIA devices"
  for r in $ROLES; do IFS='|' read -r name kind_ port <<< "$r"
    log "$1: $name: $(running $name && echo running || echo STOPPED), $(ready $name $kind_ && echo ready || echo 'NOT ready'), $(logs $name | grep -o 'P2P: hostname=[^,]*' | tail -n 1), address $(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $name 2>/dev/null); error lines: $(logs $name | grep -c -i 'error\|traceback')"
  done
}
up() { curl -s -m 2 http://127.0.0.1:$API/v1/models > /dev/null 2>&1 && [ "$(registered | wc -l)" -ge 4 ]; }

kind=image_disagg_at_once; log "E $kind: five containers started at once on the network $NET"
docker network create $NET > /dev/null 2>> $LOG
head; for r in $ROLES; do IFS='|' read -r name kind_ port <<< "$r"; role $name $kind_ $port; done
for _ in $(seq 180); do up && break; sleep 5; done
sleep 10; report $kind; log "$kind: GPU 2 $(gpu)"
if up; then draw $kind 4; report $kind; E_OK=1
else E_OK=0; log "E FAILED to come up: the head's last lines: $(logs diffu-sglang-head-0 | tail -n 6 | cut -c1-500)"
  for r in $ROLES; do IFS='|' read -r name kind_ port <<< "$r"; log "$kind: $name's last lines: $(logs $name | tail -n 4 | cut -c1-400)"; done
fi
stop_all $kind; log "$kind: stopped; GPU 2 $(gpu)"

if [ $E_OK = 0 ]; then
  kind=image_disagg_in_order; log "E2 $kind: the guide's order: each role once the one before is ready, the head last"
  docker network create $NET > /dev/null 2>> $LOG; ok=1
  for r in $ROLES; do IFS='|' read -r name kind_ port <<< "$r"; role $name $kind_ $port
    for _ in $(seq 96); do ready $name $kind_ && break; running $name || break; sleep 5; done
    ready $name $kind_ || { ok=0; log "$kind FAILED: $name did not come up: $(logs $name | tail -n 6 | cut -c1-500)"; break; }
  done
  if [ $ok = 1 ]; then head; for _ in $(seq 96); do up && break; sleep 5; done; sleep 10; report $kind
    if up; then draw $kind 4; report $kind; else log "E2 FAILED: the head's last lines: $(logs diffu-sglang-head-0 | tail -n 6 | cut -c1-500)"; fi
  fi
  stop_all $kind; log "$kind: stopped; GPU 2 $(gpu)"
fi
