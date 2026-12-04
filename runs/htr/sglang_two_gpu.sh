#!/bin/bash
# 3 Dec, evening: GPUs 0 and 1 are free until 4 Dec 09:00 (Gabriel, 22:10), so the two things section 13 of
# docs/INFERENCE.md lists as "not verified (one free GPU here)" are run, with the image diffu-sglang:once in
# containers run as the manifests' pods. GPU 2, the pool read and the no-label read are NOT touched.
#
#   ONE  one server on GPU 0 (server.yaml's command), diffu-run with one actor, 4 pages: the seconds a page on this
#        card tonight, to set the others against.
#   TWO  deploy/sglang/disaggregated.yaml's own launchers: the front on GPU 0, one further denoiser on GPU 1;
#        diffu-run with two actors, 12 pages. Are the pages the bytes of 1 Dec? Does each GPU draw a page in the
#        time one server does, so that two GPUs draw twice the pages an hour?
#   CFG  one server given both GPUs, the guided and the unguided pass of a step on a GPU each (SGLang's
#        --enable-cfg-parallel, which its MOSS-Image pipeline supports): seconds a page, and are the bytes the same?
#
# Run: tmux new -d -s twogpu "bash runs/htr/sglang_two_gpu.sh". Log: runs/htr/guide_check.log
# Environment: ONLY (a list of ONE TWO CFG, default all three), PAGES_TWO (12), ACTORS_TWO (2: more than the two
# denoisers puts two pages at a denoiser at once), PAGES_CFG (4), TAG (added to the names of a run's files).
# Never start or stop another check while this runs: sglang_three_gpu.sh uses the same container names, and its
# cleanup removed this one's containers in the middle of the first run (3 Dec 22:27, 10 of 12 pages drawn).
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/guide_check.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
IMGO=diffu-sglang:once
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out
MODELS=/mnt/scratch/gabriel/models/moss; M=$MODELS/hf-diffu-moss-above; MM=$MODELS/moss-diffu-moss-above
API=30087; NET=diffu-sglang-check
ENV=/mnt/scratch/gabriel/envs/guide_check; PY=$ENV/bin/python
NS=htr; DOMAIN=$NS.svc.cluster.local
FRONT_DNS=diffu-sglang-front-0.diffu-sglang-front.$DOMAIN; DENOISER_DNS=diffu-sglang-denoiser-0.diffu-sglang-denoiser.$DOMAIN
ALL="diffu-sglang-one diffu-sglang-front-0 diffu-sglang-denoiser-0"
POD=(--user 10001:10001 --read-only --tmpfs /tmp:exec,mode=1777 --shm-size 16g --cap-drop ALL --security-opt no-new-privileges -v "$MODELS:$MODELS:ro")
ONLY=${ONLY:-ONE TWO CFG}; PAGES_TWO=${PAGES_TWO:-12}; ACTORS_TWO=${ACTORS_TWO:-2}; PAGES_CFG=${PAGES_CFG:-4}; TAG=${TAG:-}
SERVE=(sglang serve --model-type diffusion --model-path "$M" --disable-autocast true --attention-backend sage_attn
  --component-attention-backends text_encoder=torch_sdpa --warmup-mode off --host 0.0.0.0 --port 30000 --output-path "" --input-save-path "")
gpu() { nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 0,1 | tr '\n' ';'; }
clean() { sed -E 's/\x1b\[[0-9;]*m//g' | grep -v '^ *$'; }
logs() { docker logs "$1" 2>&1 | clean; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
healthy() { [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API/health" 2>/dev/null)" = 200 ]; }
stop_all() {
  for c in $ALL; do docker inspect "$c" > /dev/null 2>&1 || continue; docker logs "$c" > "$O/$1.$c.log" 2>&1; docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1; done
  docker network rm $NET > /dev/null 2>&1; sleep 10
}
run=; sampler=
finish() {
  [ -n "$sampler" ] && kill "$sampler" 2>/dev/null
  [ -n "$run" ] && kill "$run" 2>/dev/null
  stop_all twogpu_last
  log "finished (two GPUs); cards $(gpu)"
}
trap finish EXIT

# draw KIND PAGES ACTORS: diffu-run against the server on $API; the pages set against the bytes stored on 1 Dec
draw() {
  local kind=$1 pages=$2 actors=$3 RAY=$O/$1_ray began status
  rm -rf "$RAY"; mkdir -p "$RAY"; head -n "$pages" $B/set40/jobs.jsonl > "$RAY/run.jsonl"
  echo '{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}' > "$RAY/draw.json"
  log "$kind: diffu-run, $pages pages, $actors actor(s); cards $(gpu)"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -i 0,1 -l 5 > "$RAY/gpu.csv" & sampler=$!
  began=$(date +%s)
  # RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: under `uv run` Ray would package the working directory, which holds data/htr
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout 3000 uv run diffu-run --jobs "$RAY/run.jsonl" --out "$RAY/out" \
      --model $MM --draw-settings "$RAY/draw.json" --gpus 1 --actors-per-gpu "$actors" --sglang-url http://127.0.0.1:$API > "$RAY/run.log" 2>&1 & run=$!
  wait $run; status=$?; run=
  kill "$sampler" 2>/dev/null; sampler=
  [ $status = 0 ] && log "$kind: diffu-run ended in $(( $(date +%s) - began )) s; cards $(gpu)" || log "$kind: diffu-run FAILED with $status: $(grep -v '^ *$' "$RAY/run.log" | tail -n 8 | cut -c1-600 | tr '\n' ' ')"
  log "$kind: $(RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python - "$RAY" "$O" 2>&1 <<'PY' | tr '\n' ';'
import json
import statistics
import sys

import lance

ray, out = sys.argv[1:3]
rows = {row["id"]: row for row in lance.dataset(f"{ray}/out/pages.lance").scanner(blob_handling="all_binary").to_table().to_pylist()}
ids = [json.loads(line)["id"] for line in open(f"{ray}/run.jsonl", encoding="utf-8").read().split("\n") if line]
seconds, same = [], 0
for k, page in enumerate(ids):
    row = rows.get(page)
    if row is None or row.get("error"):
        print(f"page {k}: no page: {None if row is None else row['error'][:300]}")
        continue
    seconds.append(row["seconds"])
    same += row["image"] == open(f"{out}/sglang40_ray_bf16_sage_eager/page_{k}.jpg", "rb").read()
print(f"{len(rows)} rows, {sum(bool(row.get('error')) for row in rows.values())} failed; {same} of {len(seconds)} pages the bytes stored on 1 Dec")
if seconds:
    print(f"seconds a page: {' '.join(f'{s:.1f}' for s in seconds)} (median {statistics.median(seconds):.1f})")
busy = {}
for line in open(f"{ray}/gpu.csv", encoding="utf-8").read().split("\n"):
    part = [x.strip() for x in line.split(",")]
    if len(part) == 3:
        busy.setdefault(part[0], []).append((float(part[1]), float(part[2])))
for card, values in sorted(busy.items()):
    print(f"GPU {card}: busy {sum(v[0] for v in values) / len(values):.0f} % on average over the run, at most {max(v[1] for v in values) / 1024:.1f} GiB")
PY
)"
}

for c in $ALL; do docker rm -f "$c" > /dev/null 2>&1; done; docker network rm $NET > /dev/null 2>&1
log "two GPUs: GPU 0 and GPU 1 (free until 4 Dec 09:00); GPU 2 and the pool read are left alone; cards $(gpu); parts: $ONLY"

# ── ONE: one server on GPU 0 ────────────────────────────────────────────────────────────────────────────────────────
if [[ " $ONLY " == *" ONE "* ]]; then
  kind=twogpu_one
  docker run -d --name diffu-sglang-one --gpus device=0 "${POD[@]}" -p 127.0.0.1:$API:30000 $IMGO "${SERVE[@]}" --num-gpus 1 > /dev/null 2>> $LOG
  began=$(date +%s); for _ in $(seq 180); do healthy && break; running diffu-sglang-one || break; sleep 5; done
  if healthy; then
    log "$kind: the server up after $(( $(date +%s) - began )) s; cards $(gpu)"
    draw $kind 4 1
  else
    log "$kind FAILED: the server is not up: $(logs diffu-sglang-one | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' ')"
  fi
  stop_all $kind
fi

# ── TWO: the front on GPU 0, a further denoiser on GPU 1 ────────────────────────────────────────────────────────────
if [[ " $ONLY " == *" TWO "* ]]; then
  kind=twogpu_disagg$TAG
  $PY - "$O/$kind" > $O/$kind.extract.log 2>&1 <<'PY'
import re
import sys

import yaml

raw = open("deploy/sglang/disaggregated.yaml", encoding="utf-8").read()
text = raw.replace("<gpu node label>: <value>", "gpu: value").replace("/models/hf-<dit-name>", "MODEL_PATH")
text = re.sub(r"<[A-Za-z][A-Za-z0-9 .,-]*>", "x", text)  # the placeholders of a site
for doc in yaml.safe_load_all(text):
    if not doc or doc["kind"] != "StatefulSet":
        continue
    container = doc["spec"]["template"]["spec"]["containers"][0]
    args = container["args"]
    assert args[:2] == ["/bin/bash", "-c"] and len(args) == 3, args[:2]
    name = doc["metadata"]["name"]
    open(f"{sys.argv[1]}.{name}.sh", "w", encoding="utf-8").write(args[2])
    values = {entry["name"]: entry.get("value") for entry in container.get("env", [])}
    if "PAGE_TIMEOUT_SECONDS" in values:
        open(f"{sys.argv[1]}.page_timeout", "w", encoding="utf-8").write(values["PAGE_TIMEOUT_SECONDS"])
    print(name, len(args[2].split("\n")), "lines")
PY
  FRONT_LAUNCHER=$(cat $O/$kind.diffu-sglang-front.sh 2>/dev/null); DENOISER_LAUNCHER=$(cat $O/$kind.diffu-sglang-denoiser.sh 2>/dev/null)
  TIMEOUT=$(cat $O/$kind.page_timeout 2>/dev/null)
  if [ -n "$FRONT_LAUNCHER" ] && [ -n "$DENOISER_LAUNCHER" ] && [ -n "$TIMEOUT" ]; then
    docker network create $NET > /dev/null 2>> $LOG
    docker run -d --name diffu-sglang-front-0 --hostname diffu-sglang-front-0 --network $NET --network-alias $FRONT_DNS --gpus device=0 "${POD[@]}" -p 127.0.0.1:$API:30000 \
        -e EXTRA_DENOISERS=1 -e PAGE_TIMEOUT_SECONDS=$TIMEOUT -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$FRONT_LAUNCHER" > /dev/null 2>> $LOG
    docker run -d --name diffu-sglang-denoiser-0 --hostname diffu-sglang-denoiser-0 --network $NET --network-alias $DENOISER_DNS --gpus device=1 "${POD[@]}" \
        -e MODEL_PATH=$M -e POD_NAMESPACE=$NS -e CLUSTER_DOMAIN=cluster.local $IMGO /bin/bash -c "$DENOISER_LAUNCHER" > /dev/null 2>> $LOG
    registered() { logs diffu-sglang-front-0 | grep -o 'registered RoleType\.[A-Z]*\[[0-9]*\]' | sort -u | tr '\n' ' '; }
    began=$(date +%s); for _ in $(seq 600); do healthy && [ "$(registered | wc -w)" -ge 8 ] && break; running diffu-sglang-front-0 || break; sleep 1; done
    if healthy && [ "$(registered | wc -w)" -ge 8 ]; then
      log "$kind: up after $(( $(date +%s) - began )) s: $(registered); cards $(gpu)"
      draw $kind "$PAGES_TWO" "$ACTORS_TWO"
      log "$kind: pages finished by the front's denoiser (GPU 0) $(logs diffu-sglang-front-0 | grep -c '^\[denoiser\].*DenoisingStage\] finished'), by the further denoiser (GPU 1) $(logs diffu-sglang-denoiser-0 | grep -c 'DenoisingStage\] finished'); errors in the logs: front $(logs diffu-sglang-front-0 | grep -c -i 'traceback\|out of memory'), other $(logs diffu-sglang-denoiser-0 | grep -c -i 'traceback\|out of memory')"
    else
      log "$kind FAILED: not up: registered $(registered); front: $(logs diffu-sglang-front-0 | grep -v 'it/s\]' | tail -n 6 | cut -c1-500 | tr '\n' ' '); other: $(logs diffu-sglang-denoiser-0 | grep -v 'it/s\]' | tail -n 4 | cut -c1-400 | tr '\n' ' ')"
    fi
  else
    log "$kind FAILED: the manifest's launchers were not read: $(tail -n 3 $O/$kind.extract.log | tr '\n' ' ')"
  fi
  stop_all $kind
fi

# ── CFG: one server on both GPUs, a pass of each step on each ───────────────────────────────────────────────────────
if [[ " $ONLY " == *" CFG "* ]]; then
  kind=twogpu_cfg$TAG
  docker run -d --name diffu-sglang-one --gpus '"device=0,1"' "${POD[@]}" -p 127.0.0.1:$API:30000 $IMGO "${SERVE[@]}" --num-gpus 2 --enable-cfg-parallel true > /dev/null 2>> $LOG
  began=$(date +%s); for _ in $(seq 180); do healthy && break; running diffu-sglang-one || break; sleep 5; done
  if healthy; then
    log "$kind: the server up after $(( $(date +%s) - began )) s; cards $(gpu); its words on the passes: $(logs diffu-sglang-one | grep -i 'cfg' | head -n 4 | cut -c1-300 | tr '\n' ' ')"
    draw $kind "$PAGES_CFG" 1
    log "$kind: errors in the log: $(logs diffu-sglang-one | grep -c -i 'traceback\|out of memory'); $(logs diffu-sglang-one | grep -i 'traceback' -A 12 | tail -n 6 | cut -c1-300 | tr '\n' ' ')"
  else
    log "$kind FAILED: the server is not up: $(logs diffu-sglang-one | grep -v 'it/s\]' | tail -n 8 | cut -c1-600 | tr '\n' ' ')"
  fi
  stop_all $kind
fi
