#!/usr/bin/env bash
# Run one of the browser checks of this folder in a container that has NO GPU: headless Chromium on its software
# WebGPU adapter, the built site and the packs mounted read-only, no network.
#
#   bun run build && e2e/docker.sh adapter-probe.mjs
#   e2e/docker.sh read-check.mjs pack=q4 backend=webgpu-software image=/work/ref/made_crop_512x384.png \
#       ref=/work/ref/cases.json case=made_crop_512x384
#
# No browser may touch this server's NVIDIA GPUs: the container is started without --gpus and without
# --privileged, on the plain runc runtime, so no NVIDIA device node or library exists inside it, and
# e2e/browser.mjs refuses to launch anywhere else.
# The compute processes on the GPUs are listed before and after, and must be the same.
# OUT (default /mnt/scratch/gabriel/htr/onnx_1207/webtest) is mounted at /work: results, logs, screenshots.
# NETWORK (default none) is the container's network; NETWORK=bridge only for the Riksarkivet check, which fetches
# from oai-pmh.riksarkivet.se and lbiiif.riksarkivet.se.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-mcr.microsoft.com/playwright:v1.65.2-noble}"   # the tag of the installed playwright-core
PACKS="${HTR_PACKS:-/mnt/scratch/gabriel/htr/onnx_1207}"
MODEL="${HTR_MODEL:-/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader}"
OUT="${OUT:-/mnt/scratch/gabriel/htr/onnx_1207/webtest}"
script="${1:?which check, e.g. adapter-probe.mjs}"; shift
mkdir -p "$OUT"
[ -f "$here/build/index.html" ] || { echo "no build/: run 'bun run build' first" >&2; exit 1; }

gpu_apps() { timeout 10 nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>&1 || echo "nvidia-smi failed ($?)"; }
before="$(gpu_apps)"
status=0
docker run --rm --name htr-webtest --runtime runc -e NVIDIA_VISIBLE_DEVICES=void \
  --network "${NETWORK:-none}" --cpus "${CPUS:-8}" --cpu-shares 256 --memory "${MEMORY:-48g}" --shm-size 4g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp/home -e OUT_DIR=/work -e HTR_PACKS=/packs -e HTR_MODEL=/model \
  -e WEBGPU_FLAGS -e CHANNEL \
  -v "$here":/app:ro -v "$PACKS":/packs:ro \
  -v "$MODEL/tokenizer.json":/model/tokenizer.json:ro -v "$MODEL/tokenizer_config.json":/model/tokenizer_config.json:ro \
  -v "$OUT":/work \
  -w /app "$IMAGE" bash -c '
    mkdir -p "$HOME"
    nice -n 10 node scripts/serve.mjs > /work/serve.log 2>&1 &
    server=$!
    for _ in $(seq 50); do (exec 3<>/dev/tcp/127.0.0.1/8765) 2>/dev/null && break; sleep 0.2; done
    nice -n 10 node "e2e/$0" "$@"; status=$?
    kill -TERM "$server"; wait "$server" 2>/dev/null
    exit $status' "$script" "$@" || status=$?
after="$(gpu_apps)"
if [ "$before" = "$after" ]; then
  echo "GPU compute processes: the same before and after ($(( $(printf '%s\n' "$after" | wc -l) - 1 )) processes)"
else
  # Other people's jobs start and stop on their own; what matters is that no browser process is among them.
  echo "GPU compute processes changed during the check:"; diff <(printf '%s\n' "$before") <(printf '%s\n' "$after") || true
fi
exit "$status"
