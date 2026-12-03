#!/bin/bash
# 3 Dec, after sglang_image_gpu.sh. Its disaggregated run (five containers) registered every role by name, the head
# without a GPU, all started at once, and then drew no page (HTTP 500): the head saves the uploaded sample page to a
# file of its own and hands the encoder the file's PATH, which an encoder on another machine cannot open
# (FileNotFoundError in its InputValidationStage). Every run before was on one machine. The other way SGLang has, the
# sample inside the request as a data URL, is a form field, and its form parser refuses a field over 1 MB (our
# samples are 2.2 to 2.7 MB). So the head and the encoder must share the folder the sample is written to.
# Also found: by default (--input-save-path inputs/uploads) the server keeps every sample it is sent, for ever, below
# the folder it was started in (125 files, 260 MB from the tests here); --input-save-path "" makes it a temporary
# folder a request, removed when the request ends.
#   D2  One server in a container, as D, with --input-save-path "": 3 pages against the 1 Dec files; what /tmp holds.
#   H   The host's server straight after (the environment the guide's block built, the guide's command with
#       --input-save-path ""): 3 pages. D's pages took 62.7 and 64.4 s against 60.3 and 61.0 s on the host a quarter
#       of an hour before: the container, or the card (it runs at its 300 W cap, the clock follows its temperature)?
#   D3  The container again with Docker's system-call filter off (--security-opt seccomp=unconfined): 3 pages.
#   E3  Disaggregated as ONE POD for the head and the encoder: the two containers share a network namespace and a
#       folder (/shared; the head's TMPDIR, read-only in the encoder), the head with --input-save-path ""; two
#       denoisers and one decoder in containers of their own, every role told its name, all started at once.
#       4 pages against the 1 Dec files; what /shared holds afterwards.
# The card's temperature, power, clock and throttle flags every 5 s in $O/image2_gpu_state.csv.
# Pauses the pool read and the no-label read (it reads through the pool read's server) and starts both again at its
# end, whatever happened. Run: tmux new -d -s quant "bash runs/htr/sglang_image_gpu2.sh". Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMG=diffu-sglang:dev; B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; REF=$O/http3_sage_eager_a
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; API=30087; NET=diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python; SHARED=$B/shared_tmp
ALL="diffu-sglang-one diffu-sglang-front-0-encoder diffu-sglang-front-0 diffu-sglang-denoiser-0 diffu-sglang-denoiser-1 diffu-sglang-decoder-0"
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
stop_all() {  # the containers' logs kept, each stopped as Kubernetes stops a pod (SIGTERM, then SIGKILL), removed
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
finish() {
  [ -n "${host_pid:-}" ] && kill -INT $host_pid 2>/dev/null; stop_all image2_last; [ -n "${watch:-}" ] && kill $watch 2>/dev/null
  log "finished (the image's second GPU check); card $(gpu)"
  sleep 20; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
trap finish EXIT

docker image inspect $IMG > /dev/null 2>&1 || { log "second image check left out: no $IMG"; exit 1; }
log "second image check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1
( while sleep 5; do nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,clocks.current.graphics,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap --format=csv,noheader -i 2; done > $O/image2_gpu_state.csv 2>&1 ) & watch=$!

# one server in a container: one KIND, and the options before the image
one() {  # one KIND [docker option ...]
  local kind=$1; shift
  log "$kind: sglang serve in a container${*:+ ($*)}; card $(gpu)"
  docker run -d --name diffu-sglang-one "${GPU[@]}" "${POD[@]}" "$@" -p 127.0.0.1:$API:$API $IMG \
      sglang serve $COMMON --num-gpus 1 --host 0.0.0.0 --port $API --output-path "" --input-save-path "" > /dev/null 2>> $LOG
  for _ in $(seq 120); do curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1 && break; running diffu-sglang-one || break; sleep 5; done
  if curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1; then draw $kind 3
    log "$kind: /tmp holds $(docker exec diffu-sglang-one bash -c 'du -sh /tmp | cut -f1; echo "; below it:"; ls -A /tmp | tr "\n" " "; echo "; sample files kept:"; find /tmp -name "*sample*" | wc -l' | tr '\n' ' ' | cut -c1-300); errors in its log: $(logs diffu-sglang-one | grep -c -i 'traceback\|read-only file system\|permission denied')"
  else log "$kind FAILED: no server: $(logs diffu-sglang-one | tail -n 8 | cut -c1-600)"; fi
  stop_all $kind
}
one image2_one_server

# H: the host's server, from a folder of its own
kind=image2_host_server; log "$kind: sglang serve on the host (the fresh environment); card $(gpu)"
mkdir -p $O/$kind.cwd
( cd $O/$kind.cwd && CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$ENV/bin:$PATH \
    exec sglang serve $COMMON --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" --input-save-path "" > $O/$kind.server.log 2>&1 ) & host_pid=$!
for _ in $(seq 120); do curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1 && break; kill -0 $host_pid 2>/dev/null || break; sleep 5; done
if curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1; then draw $kind 3
  log "$kind: the folder it was started in holds: $(ls -A $O/$kind.cwd | tr '\n' ' ')(nothing = no sample kept)"
else log "$kind FAILED: no server: $(clean < $O/$kind.server.log | tail -n 6 | cut -c1-400)"; fi
kill -INT $host_pid 2>/dev/null; for _ in $(seq 30); do kill -0 $host_pid 2>/dev/null || break; sleep 2; done; kill -TERM $host_pid 2>/dev/null
pkill -TERM -u "$USER" -f "[s]glang serve --model-type diffusion" 2>/dev/null; sleep 10; host_pid=

one image2_one_server_noseccomp --security-opt seccomp=unconfined

# E3: disaggregated, the head and the encoder as one pod
kind=image2_disagg_pod; mkdir -p $SHARED; chmod 1777 $SHARED; rm -rf ${SHARED:?}/* 2>/dev/null
log "E3 $kind: the head and the encoder share a network namespace and $SHARED; two denoisers, one decoder; all at once; card $(gpu)"
docker network create $NET > /dev/null 2>> $LOG
docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET "${POD[@]}" -v "$SHARED:/shared" -e TMPDIR=/shared -p 127.0.0.1:$API:$API $IMG \
    sglang serve $COMMON --disagg-role server --scheduler-port 31000 --host 0.0.0.0 --port $API --output-path "" --input-save-path "" \
    --encoder-urls "tcp://diffu-sglang-front-0:31110" --denoiser-urls "tcp://diffu-sglang-denoiser-0:31120;tcp://diffu-sglang-denoiser-1:31120" \
    --decoder-urls "tcp://diffu-sglang-decoder-0:31130" --disagg-timeout 1200 --log-level info > /dev/null 2>> $LOG
docker run -d --name diffu-sglang-front-0-encoder --network container:diffu-sglang-front-0 "${GPU[@]}" "${POD[@]}" -v "$SHARED:/shared:ro" $IMG \
    sglang serve $COMMON --disagg-role encoder --disagg-instance-id 0 --disagg-server-addr tcp://diffu-sglang-front-0:31000 \
    --disagg-p2p-hostname diffu-sglang-front-0 --scheduler-port 31110 --master-port 31510 --num-gpus 1 --base-gpu-id 0 --log-level info > /dev/null 2>> $LOG
for r in "diffu-sglang-denoiser-0|denoiser|31120" "diffu-sglang-denoiser-1|denoiser|31120" "diffu-sglang-decoder-0|decoder|31130"; do
  IFS='|' read -r name role port <<< "$r"
  docker run -d --name $name --hostname $name --network $NET "${GPU[@]}" "${POD[@]}" $IMG \
      sglang serve $COMMON --disagg-role $role --disagg-instance-id "${name##*-}" --disagg-server-addr tcp://diffu-sglang-front-0:31000 \
      --disagg-p2p-hostname $name --scheduler-port $port --master-port $(( port + 400 )) --num-gpus 1 --base-gpu-id 0 --log-level info > /dev/null 2>> $LOG
done
registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\] work_endpoint=[^ ]*' | sort -u; }
up() { curl -s -m 2 http://127.0.0.1:$API/v1/models > /dev/null 2>&1 && [ "$(registered | wc -l)" -ge 4 ]; }
for _ in $(seq 180); do up && break; sleep 5; done; sleep 10
log "$kind: the head registered: $(registered | tr '\n' ';'); dropped: $(logs diffu-sglang-front-0 | grep -c 'dropping registration'); card $(gpu)"
if up; then draw $kind 4
  log "$kind: pages a denoiser: $(for d in 0 1; do echo -n "denoiser-$d $(logs diffu-sglang-denoiser-$d | grep -c -i 'denoising.*complete\|DenoisingStage.*finished\|Role DENOISER.*done') "; done); /shared holds $(ls -A $SHARED | wc -l) entries after the pages ($(du -sh $SHARED | cut -f1))"
  for c in diffu-sglang-front-0 diffu-sglang-front-0-encoder diffu-sglang-denoiser-0 diffu-sglang-denoiser-1 diffu-sglang-decoder-0; do
    n=$(logs $c | grep -c -i 'traceback\|FileNotFoundError'); [ "$n" -gt 0 ] && log "$kind: $c's log has $n error lines; the last: $(logs $c | grep -i 'error' | tail -n 2 | cut -c1-300 | tr '\n' ' ')"
  done
else log "E3 FAILED to come up: the head's last lines: $(logs diffu-sglang-front-0 | tail -n 6 | cut -c1-500)"
  for c in diffu-sglang-front-0-encoder diffu-sglang-denoiser-0 diffu-sglang-denoiser-1 diffu-sglang-decoder-0; do log "$kind: $c: $(running $c && echo running || echo STOPPED); last lines: $(logs $c | tail -n 3 | cut -c1-400)"; done
fi
stop_all $kind; log "$kind: stopped; card $(gpu)"
