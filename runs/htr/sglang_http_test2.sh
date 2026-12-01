#!/bin/bash
# 1 Dec, after sglang_http_test.sh: is the HTTP path exact, and what makes a page differ from one run to the next?
# Found 1 Dec: bf16 with cuDNN attention and no compile draws the same pixels in two in-process runs (set40's 12 pages
# against the first 12 of the 40-page run), but MXFP8 + SageAttention + regional compile at guidance stop 0.5 did not
# (25-33 dB between its two runs; the same at stop 0.75 did), and the HTTP run of bf16 + SageAttention + compile is
# 23-34 dB from its in-process twin. Six short server runs, pages 0-2 of set40 each, guidance on every step:
#   cudnn_eager           against in-process sglang40_seeded_bf16_stop10: is the HTTP path exact?
#   sage_eager_a / _b     SageAttention alone, twice: is it reproducible?
#   cudnn_compile_a / _b  regional compile alone, twice: is it?
#   sage_compile_b        against the 40-page HTTP run's first pages: the production setting, twice over HTTP
# Waits for the first test to end and pauses the pool read it restarts; starts it again after. Log: moss_bench_quant.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*"; }
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; E=/mnt/scratch/gabriel/envs/attn_sm120; M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above
PORT=30082; PAGES=3
until grep -q "finished (http test)" runs/htr/moss_bench_quant.log 2>/dev/null; do sleep 20; done
sleep 75; log "pausing the pool read: pool_v4 $(wc -l < runs/htr/curate/pool_read/pool_v4_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$E/bin:$PATH
for row in "cudnn_eager|torch_cudnn_sdpa|" "sage_eager_a|sage_attn|" "sage_eager_b|sage_attn|" \
           "cudnn_compile_a|torch_cudnn_sdpa|1" "cudnn_compile_b|torch_cudnn_sdpa|1" "sage_compile_b|sage_attn|1"; do
  IFS='|' read -r name attn comp <<< "$row"; kind=http3_$name
  [ -n "$comp" ] && { ext=moss_bench_ext; flags="--enable-torch-compile true --regional-compile true"; } || { ext=diffu_sglang_moss; flags=; }
  log "$kind: the server ($attn${comp:+, regional compile})"
  PYTHONPATH=$PWD/runs/htr/moss_bench SGLANG_EXTERNAL_MODEL_PACKAGE=$ext $E/bin/sglang serve --model-type diffusion --model-path $M \
      --disable-autocast true --attention-backend $attn --component-attention-backends text_encoder=torch_sdpa $flags \
      --warmup-mode off --num-gpus 1 --host 127.0.0.1 --port $PORT --output-path "" > $O/$kind.server.log 2>&1 &
  server=$!
  for _ in $(seq 180); do curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break; kill -0 $server 2>/dev/null || break; sleep 5; done
  if curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1; then
    timeout 3600 $E/bin/python runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$PORT $O/captured $O/$kind $PAGES > $O/$kind.log 2>&1 \
      && log "$kind done; seconds $(grep '^{"page' $O/$kind.log | python3 -c "import sys,json;print([json.loads(l).get('seconds') for l in sys.stdin])")" \
      || log "$kind FAILED: $(tail -n 5 $O/$kind.log | cut -c1-400)"
  else
    log "$kind FAILED: the server did not come up: $(grep -v '^ *$' $O/$kind.server.log | tail -n 6 | cut -c1-400)"
  fi
  kill -INT $server 2>/dev/null; for _ in $(seq 30); do kill -0 $server 2>/dev/null || break; sleep 2; done
  kill -TERM $server 2>/dev/null; sleep 5; pkill -TERM -u "$USER" -f "sglang serve --model-type diffusion" 2>/dev/null; sleep 10
done
log "same pixels? (PSNR by page, JPEG beside JPEG; 138 dB is identical): $($E/bin/python -I - <<PY
import numpy as np
from PIL import Image
O="$O"
def psnr(a, b):
    try:
        x = np.asarray(Image.open(a).convert("L"), dtype=np.float32); y = np.asarray(Image.open(b).convert("L"), dtype=np.float32)
    except OSError:
        return None
    return round(float(10 * np.log10(255**2 / max(((x - y) ** 2).mean(), 1e-9))), 1)
pairs = [("http3_cudnn_eager", "sglang40_seeded_bf16_stop10", "HTTP against in-process, cuDNN, no compile"),
         ("http3_sage_eager_a", "http3_sage_eager_b", "SageAttention alone, twice"),
         ("http3_cudnn_compile_a", "http3_cudnn_compile_b", "regional compile alone, twice"),
         ("http3_sage_compile_b", "sglang40_http_bf16_sage_stop10", "SageAttention + compile, twice over HTTP"),
         ("http3_sage_compile_b", "sglang40_bf16_sage_stop10", "SageAttention + compile, HTTP against in-process"),
         ("http3_sage_eager_a", "http3_sage_compile_b", "SageAttention: compile against none"),
         ("http3_cudnn_eager", "http3_cudnn_compile_a", "cuDNN: compile against none")]
print("; ".join(f"{what}: {[psnr(f'{O}/{a}/page_{k}.jpg', f'{O}/{b}/page_{k}.jpg') for k in range($PAGES)]}" for a, b, what in pairs))
PY
)"
log "finished (http test 2)"
sleep 30; tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
