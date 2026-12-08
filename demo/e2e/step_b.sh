#!/usr/bin/env bash
# The browser checks of 8 December, one after the other (one browser at a time), each in the GPU-less container
# of e2e/docker.sh. Results: $OUT/<name>.json, .png and .log (default /mnt/scratch/gabriel/htr/onnx_1207/webtest).
#
#   bun run build && e2e/step_b.sh            # all of them
#   e2e/step_b.sh q8v_webgpu q4_decoder       # only these
#
# The container's only WebGPU adapter is SwiftShader (software, no shader-f16), so:
# - the graphs that compute in float16 cannot run on WebGPU there; the checks that include one record the error,
#   and the others keep those graphs on the CPU (cpu=...) to test the rest of the pack on WebGPU;
# - timings say nothing about a GPU.
# The reference tokens are the Python ONNX runner's for the same crop and pack (test/reference.py):
#   reference.py --out $OUT/ref --pages 0,1 --no-page-decode --decode made_crop_512x384,made_dense_512x384 \
#       --pack fp16,q4,q8,q8v,fp32_web --tokens 300
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/mnt/scratch/gabriel/htr/onnx_1207/webtest}"
crop="image=/work/ref/made_dense_512x384.png ref=/work/ref/cases.json case=made_dense_512x384 max=300"

declare -A checks=(
  # the pack that needs no float16: everything on WebGPU, on the runtime's own device (as a laptop would)
  [fp32_web_webgpu]="pack=fp32_web backend=webgpu verbose=1 $crop"
  # float16 on an adapter without shader-f16: what the runtime says
  [fp16_webgpu]="pack=fp16 backend=webgpu $crop"
  # 8-bit weights (MatMulNBits) in vision and decoder on WebGPU; the float16 token table on the CPU
  [q8v_webgpu]="pack=q8v backend=webgpu cpu=embed verbose=1 $crop"
  # 4-bit decoder (MatMulNBits) and token table (GatherBlockQuantized) on WebGPU; the float16 vision on the CPU
  [q4_decoder]="pack=q4 backend=webgpu cpu=vision verbose=1 $crop"
  # 8-bit decoder on WebGPU; float16 vision and token table on the CPU
  [q8_decoder]="pack=q8 backend=webgpu cpu=vision,embed $crop"
  # float16 decoder cannot run; everything on the CPU through WASM instead (the fallback a browser without WebGPU gets)
  [fp16_wasm]="pack=fp16 backend=wasm $crop"
  # what `auto` does on a software adapter
  [fp16_auto]="pack=fp16 backend=auto $crop"
  # a device handed to the runtime (the software adapter asked for by name): the cache stays on the CPU
  [fp32_web_software]="pack=fp32_web backend=webgpu-software $crop"
  # a page too large for the adapter (pretended: 256 KiB), then read scaled down
  [too_large]="pack=fp32_web backend=webgpu bufferLimit=262144 scaled=1 $crop"
  # the browser's JPEG decoding against Pillow's
  [jpeg_pixels]="pack=q4 backend=wasm image=/work/ref/jpeg_dense_512x384.jpg ref=/work/ref/jpeg_cases.json case=jpeg_dense_512x384 max=8"
)
order=(fp32_web_webgpu fp16_webgpu q8v_webgpu q4_decoder q8_decoder fp16_wasm fp16_auto too_large jpeg_pixels fp32_web_software)

for name in "${@:-${order[@]}}"; do
  [ -n "${checks[$name]:-}" ] || { echo "unknown check: $name" >&2; continue; }
  echo "== $name: ${checks[$name]}"
  # shellcheck disable=SC2086
  "$here/docker.sh" read-check.mjs name="$name" ${checks[$name]} > "$OUT/$name.log" 2>&1
  echo "   exit $? $(grep -a '^GPU compute' "$OUT/$name.log" | tail -1)"
done
