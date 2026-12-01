#!/bin/bash
# 1 Dec: the layout to be run in production, on one GPU (E75): SGLang Diffusion disaggregated as one encoder, TWO
# denoisers and one decoder behind one head (the head's --denoiser-urls a semicolon-separated list, the second
# denoiser --disagg-instance-id 1), every role on GPU 2 with the chosen setting (bf16, SageAttention, no compile),
# driven by diffu-run through Ray Data with two actors (--gpus 1 --actors-per-gpu 2), the first 8 pages of set40.
# Two denoisers on one GPU share it, so this shows the mechanics (both denoisers handed pages, no page lost, the same
# pages), not a speed-up: that needs a GPU a denoiser.
# Before it, the plugin as pruned on 1 Dec (d5c5a5e) on a GPU: a one-process server draws pages 0-2, which must be the
# files the server drew before the pruning (http3_sage_eager_a: SageAttention without compile draws the same bytes
# every run). The 8 pages are set beside the same pages of the one-server run (ray40), byte for byte.
# Pauses the pool read on GPU 2 and starts it again after. Log: runs/htr/moss_bench_quant.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*"; }
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; E=/mnt/scratch/gabriel/envs/attn_sm120
M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above; MM=/mnt/scratch/gabriel/models/moss/moss-diffu-moss-above
HEAD=31000; API=30085; RAY=$O/ray8_disagg; OURPATH=$PATH
log "pausing the pool read: pool_v4 $(wc -l < runs/htr/curate/pool_read/pool_v4_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss
export MC_FORCE_TCP=1 MOONCAKE_PROTOCOL=tcp
serve() { CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$E/bin:$PATH $E/bin/sglang serve --model-type diffusion --model-path $M \
    --disable-autocast true --attention-backend sage_attn --component-attention-backends text_encoder=torch_sdpa --warmup-mode off "$@"; }
stop_all() {
  for pid in $pids; do kill -INT $pid 2>/dev/null; done
  for _ in $(seq 30); do alive=0; for pid in $pids; do kill -0 $pid 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 2; done
  for pid in $pids; do kill -TERM $pid 2>/dev/null; done; sleep 5
  pkill -TERM -u "$USER" -f "[s]glang serve --model-type diffusion" 2>/dev/null; sleep 10
}
# 1. the pruned plugin, one process
kind=http3_sage_eager_pruned; log "$kind: the server"
serve --num-gpus 1 --host 127.0.0.1 --port $API --output-path "" > $O/$kind.server.log 2>&1 & pids=$!
for _ in $(seq 180); do curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1 && break; kill -0 $pids 2>/dev/null || break; sleep 5; done
if curl -s -m 2 http://127.0.0.1:$API/health > /dev/null 2>&1; then
  $E/bin/python runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$API $O/captured $O/$kind 3 > $O/$kind.log 2>&1
  log "$kind: seconds $(grep '^{"page' $O/$kind.log | python3 -c "import sys,json;print([json.loads(l).get('seconds') for l in sys.stdin])"); the files the server drew before the pruning: $(for k in 0 1 2; do cmp -s $O/$kind/page_$k.png $O/http3_sage_eager_a/page_$k.png && echo -n 'yes ' || echo -n 'NO '; done)"
else
  log "$kind FAILED: the server did not come up: $(grep -v '^ *$' $O/$kind.server.log | sed -E 's/\x1b\[[0-9;]*m//g' | tail -n 6 | cut -c1-400)"
fi
stop_all; log "$kind: stopped; GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
# 2. one encoder, two denoisers, one decoder, a head; diffu-run with two actors
kind=disagg8; pids=; ok=1; log "$kind: the roles (SageAttention, no compile)"
for row in "encoder|encoder|31110|0" "denoiser1|denoiser|31120|0" "denoiser2|denoiser|31121|1" "decoder|decoder|31130|0"; do
  IFS='|' read -r name role port instance <<< "$row"
  serve --disagg-role $role --disagg-instance-id $instance --disagg-server-addr tcp://127.0.0.1:$HEAD --scheduler-port $port \
      --master-port $((port + 400)) --num-gpus 1 --base-gpu-id 0 --log-level info > $O/$kind.$name.log 2>&1 &
  pid=$!; pids="$pids $pid"
  for _ in $(seq 180); do grep -q "Role ${role^^} ready" $O/$kind.$name.log 2>/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
  grep -q "Role ${role^^} ready" $O/$kind.$name.log 2>/dev/null || { ok=0; log "$kind FAILED: $name did not come up: $(grep -v '^ *$' $O/$kind.$name.log | sed -E 's/\x1b\[[0-9;]*m//g' | tail -n 8 | cut -c1-500)"; break; }
  log "$kind: $name ready; GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
done
if [ $ok = 1 ]; then
  serve --disagg-role server --scheduler-port $HEAD --host 127.0.0.1 --port $API --output-path "" --log-level info \
      --encoder-urls "tcp://127.0.0.1:31110" --denoiser-urls "tcp://127.0.0.1:31120;tcp://127.0.0.1:31121" \
      --decoder-urls "tcp://127.0.0.1:31130" --disagg-timeout 1200 > $O/$kind.head.log 2>&1 &
  pid=$!; pids="$pids $pid"
  for _ in $(seq 120); do curl -s -m 2 http://127.0.0.1:$API/v1/models > /dev/null 2>&1 && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
  if curl -s -m 2 http://127.0.0.1:$API/v1/models > /dev/null 2>&1; then
    log "$kind: the head answers; health: $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$API/health)"
    rm -rf $RAY; mkdir -p $RAY; head -n 8 $B/set40/jobs.jsonl > $RAY/run.jsonl
    echo '{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}' > $RAY/draw.json
    log "$kind: diffu-run, 8 pages, two actors"; began=$(date +%s)
    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 PATH=$OURPATH timeout 3600 uv run diffu-run --jobs $RAY/run.jsonl --out $RAY/out --model $MM \
        --draw-settings $RAY/draw.json --gpus 1 --actors-per-gpu 2 --sglang-url http://127.0.0.1:$API > $RAY/run.log 2>&1 \
      && log "$kind: diffu-run ended in $(( $(date +%s) - began )) s" || log "$kind FAILED: $(grep -v '^ *$' $RAY/run.log | tail -n 8 | cut -c1-500)"
    log "$kind: pages a denoiser was handed: denoiser1 $(grep -c 'DenoisingStage\] started' $O/$kind.denoiser1.log), denoiser2 $(grep -c 'DenoisingStage\] started' $O/$kind.denoiser2.log); GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
    log "$kind: the table against the one-server run: $(PATH=$OURPATH CUDA_VISIBLE_DEVICES= uv run python -I - <<PY 2>&1 | grep -v "Warning\|warnings.warn" | tail -n 12
import json
from statistics import fmean, median
import lance
O = "$O"
def rows(path):
    return {row["id"]: row for row in lance.dataset(path).scanner(blob_handling="all_binary").to_table().to_pylist()}
new, old = rows(f"{O}/ray8_disagg/out/pages.lance"), rows(f"{O}/ray40/out/pages.lance")
ids = [json.loads(line)["id"] for line in open(f"{O}/ray8_disagg/run.jsonl", encoding="utf-8").read().split("\n") if line]
drawn = [new[i] for i in ids if i in new and not new[i].get("error")]
print(len(new), "rows;", sum(bool(r.get("error")) for r in new.values()), "failed;", [str(r["error"])[:160] for r in new.values() if r.get("error")][:2])
print("the same image bytes as the one-server run:", [i in new and new[i]["image"] == old[i]["image"] for i in ids])
if drawn:
    print("seconds a page on an actor:", [round(r["seconds"], 1) for r in drawn], "median", round(median(r["seconds"] for r in drawn), 1), "; read-back", round(100 * fmean(fmean(l["cer"] for l in r["lines"]) for r in drawn), 2), "% (one server, the same pages:", round(100 * fmean(fmean(l["cer"] for l in old[i]["lines"]) for i in ids), 2), "%)")
PY
)"
  else
    log "$kind FAILED: the head did not come up: $(grep -v '^ *$' $O/$kind.head.log | sed -E 's/\x1b\[[0-9;]*m//g' | tail -n 8 | cut -c1-500)"
  fi
fi
stop_all; log "finished (disagg2 test); GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
sleep 30; tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
