#!/bin/bash
# 1 Dec: SGLang Diffusion as an HTTP server with our plugin (step 1 of the Ray Data path, E75): `sglang serve` with the
# setting that lost nothing on 40 pages (bf16, SageAttention 2, regional compile, guidance on every step), every
# captured page of set40 sent to POST /v1/images/edits with its own noise seed, then read back and set beside the same
# setting drawn in-process on 30 Nov (sglang40_bf16_sage_stop10: 60.6 s a page). The pool read on GPU 2 is paused for
# it and started again after. Run in tmux: tmux new -d -s quant "bash runs/htr/sglang_http_test.sh"
# Log: runs/htr/moss_bench_quant.log; the server's: $O/sglang40_http_server.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*"; }
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; E=/mnt/scratch/gabriel/envs/attn_sm120; M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above
PORT=30081; kind=sglang40_http_bf16_sage_stop10
log "pausing the pool read: pool_v4 $(wc -l < runs/htr/curate/pool_read/pool_v4_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$E/bin:$PATH
log "$kind: the server"
PYTHONPATH=$PWD/runs/htr/moss_bench SGLANG_EXTERNAL_MODEL_PACKAGE=moss_bench_ext $E/bin/sglang serve --model-type diffusion --model-path $M \
    --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa \
    --enable-torch-compile true --regional-compile true --warmup-mode off --num-gpus 1 --host 127.0.0.1 --port $PORT \
    --output-path "" > $O/sglang40_http_server.log 2>&1 &
server=$!
for _ in $(seq 180); do  # up to 15 minutes to load
  curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break
  kill -0 $server 2>/dev/null || break
  sleep 5
done
if curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1; then
  log "$kind: the server answers; drawing"
  ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2; done > $O/$kind.mem ) & watch=$!
  timeout 7200 $E/bin/python runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$PORT $O/captured $O/$kind > $O/$kind.log 2>&1 \
    && log "$kind done; peak $(sort -n $O/$kind.mem | tail -n 1) MiB; seconds $(grep '^{"page' $O/$kind.log | python3 -c "import sys,json;print([json.loads(l).get('seconds') for l in sys.stdin])")" \
    || log "$kind FAILED: $(tail -n 5 $O/$kind.log | cut -c1-400)"
  kill $watch 2>/dev/null
else
  log "$kind FAILED: the server did not come up: $(grep -v '^ *$' $O/sglang40_http_server.log | tail -n 6 | cut -c1-400)"
fi
kill -INT $server 2>/dev/null; for _ in $(seq 30); do kill -0 $server 2>/dev/null || break; sleep 2; done
kill -TERM $server 2>/dev/null; sleep 5; pkill -TERM -u "$USER" -f "sglang serve --model-type diffusion" 2>/dev/null; sleep 10
log "GPU 2 after the server: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
SCORE_PAGES=40 timeout 3600 uv run python runs/htr/moss_bench/score_sglang.py cuda > $O/scores40.log 2>&1 && log "scores, 40 pages: $(grep CER $O/scores40.log | tr '\n' ';')" || log "scores40 FAILED: $(tail -n 4 $O/scores40.log | cut -c1-400)"
log "finished (http test)"
sleep 30; tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
