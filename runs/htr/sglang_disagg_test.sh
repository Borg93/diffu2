#!/bin/bash
# 1 Dec: SGLang Diffusion's disaggregated server with our plugin, every role on GPU 2 (step 3 of the Ray Data path,
# E75): the encoder role (text encoder, and the VAE for the sample page: the plugin's fix d03664e), the denoiser role
# (the DiT) and the decoder role (the VAE) as three `sglang serve` processes and a head that takes the HTTP requests,
# tensors passed between them by Mooncake over TCP (mooncake-transfer-engine-cuda13 in envs/attn_sm120), launched as
# SGLang's own test does (test/single_test_file/test_disagg_server.py): the roles one by one, then the head.
# Pages 0-2 of set40 through /v1/images/edits, twice:
#   disagg3_cudnn_eager    bf16, cuDNN attention, no compile: against the one-process server's http3_cudnn_eager
#                          (a setting that draws the same pixels every run): does the split draw the same page?
#   disagg3_sage_compile   the setting chosen (SageAttention, regional compile): its seconds a page beside one process
# Two GPUs (encoder and decoder on one, the DiT on another) wait for a free second GPU.
# Waits for sglang_http_test2.sh to end and pauses the pool read it restarts; starts it again after.
# Log: runs/htr/moss_bench_quant.log; each process's: $O/disagg3_<name>.<role>.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*"; }
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; E=/mnt/scratch/gabriel/envs/attn_sm120; M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above
HEAD=31000; API=30083; PAGES=3
if [ "${NOWAIT:-0}" != 1 ]; then
  until grep -q "finished (http test 2)" runs/htr/moss_bench_quant.log 2>/dev/null; do sleep 20; done
  sleep 75
fi
log "pausing the pool read: pool_v4 $(wc -l < runs/htr/curate/pool_read/pool_v4_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$E/bin:$PATH
export MC_FORCE_TCP=1 MOONCAKE_PROTOCOL=tcp PYTHONPATH=$PWD/runs/htr/moss_bench
stop_all() {
  for pid in $pids; do kill -INT $pid 2>/dev/null; done
  for _ in $(seq 30); do alive=0; for pid in $pids; do kill -0 $pid 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 2; done
  for pid in $pids; do kill -TERM $pid 2>/dev/null; done; sleep 5
  pkill -TERM -u "$USER" -f "sglang serve --model-type diffusion" 2>/dev/null; sleep 10
}
for row in "cudnn_eager|torch_cudnn_sdpa|" "sage_compile|sage_attn|1"; do
  IFS='|' read -r name attn comp <<< "$row"; kind=disagg3_$name; pids=; ok=1
  [ -n "$comp" ] && { ext=moss_bench_ext; flags="--enable-torch-compile true --regional-compile true"; } || { ext=diffu_sglang_moss; flags=; }
  export SGLANG_EXTERNAL_MODEL_PACKAGE=$ext  # every process, the head too: it reads the plugin's request fields
  common="--model-type diffusion --model-path $M --disable-autocast true --attention-backend $attn --component-attention-backends text_encoder=torch_sdpa $flags --warmup-mode off --log-level info"
  log "$kind: the roles ($attn${comp:+, regional compile})"
  port=31110
  for role in encoder denoiser decoder; do
    $E/bin/sglang serve $common --disagg-role $role --disagg-server-addr tcp://127.0.0.1:$HEAD --scheduler-port $port \
        --master-port $((port + 400)) --num-gpus 1 --base-gpu-id 0 > $O/$kind.$role.log 2>&1 &
    pid=$!; pids="$pids $pid"
    for _ in $(seq 180); do grep -q "Role ${role^^} ready" $O/$kind.$role.log 2>/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
    grep -q "Role ${role^^} ready" $O/$kind.$role.log 2>/dev/null || { ok=0; log "$kind FAILED: the $role role did not come up: $(grep -v '^ *$' $O/$kind.$role.log | sed -E 's/\x1b\[[0-9;]*m//g' | tail -n 8 | cut -c1-500)"; break; }
    log "$kind: $role ready; GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
    port=$((port + 10))
  done
  if [ $ok = 1 ]; then
    $E/bin/sglang serve $common --disagg-role server --scheduler-port $HEAD --host 127.0.0.1 --port $API --output-path "" \
        --encoder-urls tcp://127.0.0.1:31110 --denoiser-urls tcp://127.0.0.1:31120 --decoder-urls tcp://127.0.0.1:31130 \
        --disagg-timeout 1200 > $O/$kind.head.log 2>&1 &
    pid=$!; pids="$pids $pid"
    for _ in $(seq 120); do curl -s -m 2 http://127.0.0.1:$API/v1/models > /dev/null 2>&1 && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
    if curl -s -m 2 http://127.0.0.1:$API/v1/models > /dev/null 2>&1; then
      log "$kind: the head answers; drawing"
      timeout 3600 $E/bin/python runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$kind $PAGES > $O/$kind.log 2>&1
      log "$kind drew: $(grep '^{"page' $O/$kind.log | cut -c1-260 | tr '\n' ' ')"
    else
      log "$kind FAILED: the head did not come up: $(grep -v '^ *$' $O/$kind.head.log | sed -E 's/\x1b\[[0-9;]*m//g' | tail -n 8 | cut -c1-500)"
    fi
  fi
  stop_all; log "$kind: stopped; GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
done
log "the split against one process (PSNR by page, JPEG beside JPEG; 138 dB is identical): $($E/bin/python -I - <<PY
import numpy as np
from PIL import Image
O="$O"
def psnr(a, b):
    try:
        x = np.asarray(Image.open(a).convert("L"), dtype=np.float32); y = np.asarray(Image.open(b).convert("L"), dtype=np.float32)
    except OSError:
        return None
    return round(float(10 * np.log10(255**2 / max(((x - y) ** 2).mean(), 1e-9))), 1)
pairs = [("disagg3_cudnn_eager", "http3_cudnn_eager", "cuDNN, no compile"), ("disagg3_sage_compile", "http3_sage_compile_b", "SageAttention + compile")]
print("; ".join(f"{what}: {[psnr(f'{O}/{a}/page_{k}.jpg', f'{O}/{b}/page_{k}.jpg') for k in range($PAGES)]}" for a, b, what in pairs))
PY
)"
log "finished (disagg test)"
sleep 30; tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
