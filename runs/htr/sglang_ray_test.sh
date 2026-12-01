#!/bin/bash
# 1 Dec: diffu-run's SGLang engine on a GPU (step 2 of the Ray Data path, E75): all 40 pages of set40 through Ray Data,
# each drawn by an SGLang Diffusion server over HTTP (draw settings {"engine": "sglang"}, --sglang-url), judged and
# labelled by the run's actor, written to pages.lance. The server runs the setting to be used: bf16, SageAttention 2,
# no compile, guidance on every step. Found 1 Dec (sglang_http_test2.sh): that setting draws the same bytes every run
# (two servers, three pages, the PNGs equal), while regional compile does not and adds no speed to it (60.4 s a page
# against 60.7 s), so compile is left out. So the pages can be set beside:
#   pages 0-2 byte for byte against the PNGs sglang_http_bench.py drew through the same server setting
#             (http3_sage_eager_a), encoded as the table encodes them: is the actor's request the bench's?
#   all 40    read back by score_sglang.py beside the reference (bf16, cuDNN attention, every step guided), and each
#             page's read-back in the table beside the scorer's of the same image: the setting's verdict on 40 pages,
#             drawn through the whole path a production run takes.
# Before it, one page sent with a guidance_stop of 0.5: /v1/images/edits forwards no such field (read in SGLang's
# code), so the page should be the one drawn without it.
# Waits for sglang_disagg_test.sh to end and pauses the pool read it restarts; starts it again after.
# Log: runs/htr/moss_bench_quant.log; the run's: $O/ray40/run.log; the server's: $O/ray40.server.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*"; }
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out; E=/mnt/scratch/gabriel/envs/attn_sm120
M=/mnt/scratch/gabriel/models/moss/hf-diffu-moss-above; MM=/mnt/scratch/gabriel/models/moss/moss-diffu-moss-above
PORT=30084; RAY=$O/ray40; OURPATH=$PATH
if [ "${NOWAIT:-0}" != 1 ]; then
  until grep -q "finished (disagg test)" runs/htr/moss_bench_quant.log 2>/dev/null; do sleep 20; done
  sleep 75
fi
log "pausing the pool read: pool_v4 $(wc -l < runs/htr/curate/pool_read/pool_v4_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
log "ray40: the server (SageAttention, no compile)"
CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$E/bin:$PATH SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss \
  $E/bin/sglang serve --model-type diffusion --model-path $M --disable-autocast true --attention-backend sage_attn \
    --component-attention-backends text_encoder=torch_sdpa --warmup-mode off --num-gpus 1 --host 127.0.0.1 --port $PORT \
    --output-path "" > $O/ray40.server.log 2>&1 &
server=$!
for _ in $(seq 180); do curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break; kill -0 $server 2>/dev/null || break; sleep 5; done
if curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1; then
  $E/bin/python runs/htr/moss_bench/sglang_http_bench.py http://127.0.0.1:$PORT $O/captured $O/http1_sage_eager_stop05 1 '{"guidance_stop": 0.5}' > $O/http1_sage_eager_stop05.log 2>&1
  log "a guidance_stop of 0.5 sent to /v1/images/edits: $(cat $O/http1_sage_eager_stop05.log | cut -c1-200); the same file as without it: $(cmp -s $O/http1_sage_eager_stop05/page_0.png $O/http3_sage_eager_a/page_0.png && echo yes || echo NO)"
  rm -rf $RAY; mkdir -p $RAY
  cp $B/set40/jobs.jsonl $RAY/run.jsonl
  echo '{"engine": "sglang", "steps": 28, "guidance_scale": 2.0, "guidance_stop": 1.0}' > $RAY/draw.json
  log "ray40: diffu-run, 40 pages"
  began=$(date +%s)
  # RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: started by `uv run`, Ray packages the working directory for its workers; from this
  # repository's root that walks data/htr (a link to all of /mnt/work/gabriel/htr) and never ends (21:21-21:28 on 1 Dec)
  RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 PATH=$OURPATH timeout 5400 uv run diffu-run --jobs $RAY/run.jsonl --out $RAY/out --model $MM --draw-settings $RAY/draw.json \
      --gpus 1 --sglang-url http://127.0.0.1:$PORT > $RAY/run.log 2>&1 \
    && log "ray40: diffu-run ended in $(( $(date +%s) - began )) s" || log "ray40 FAILED: $(grep -v '^ *$' $RAY/run.log | tail -n 8 | cut -c1-500)"
  log "ray40: the table against the bench: $(PATH=$OURPATH CUDA_VISIBLE_DEVICES= uv run python -I - <<PY 2>&1 | tail -n 20
import io, json
from statistics import fmean
import lance
import numpy as np
from PIL import Image
from diffu_page.output import jpeg_bytes
O = "$O"
rows = {row["id"]: row for row in lance.dataset(f"{O}/ray40/out/pages.lance").to_table().to_pylist()}
ids = [json.loads(line)["id"] for line in open(f"{O}/ray40/run.jsonl", encoding="utf-8").read().split("\n") if line]
out = f"{O}/sglang40_ray_bf16_sage_eager"
import os
os.makedirs(out, exist_ok=True)
cers = []
print(len(rows), "rows;", sum(bool(row.get("error")) for row in rows.values()), "failed")
for k, page in enumerate(ids):
    row = rows.get(page)
    if row is None or row.get("error"):
        print(k, page, "no page:", None if row is None else row["error"][:200]); continue
    open(f"{out}/page_{k}.jpg", "wb").write(row["image"])  # the table's own JPEG, for score_sglang.py beside the other runs
    cers.append(fmean(line["cer"] for line in row["lines"]))
    if k < 3:
        same = row["image"] == jpeg_bytes(Image.open(f"{O}/http3_sage_eager_a/page_{k}.png").convert("RGB"))
        print(f"{k} {page}: {row['seconds']:.1f} s; the bytes of the bench's PNG encoded alike: {same}")
print("seconds a page, median:", round(sorted(row["seconds"] for row in rows.values() if not row.get("error"))[len(cers) // 2], 1), "; mean CER in the table:", round(fmean(cers), 4), "over", len(cers), "pages")
json.dump(cers, open(f"{O}/ray40/table_cers.json", "w"))
PY
)"
else
  log "ray40 FAILED: the server did not come up: $(grep -v '^ *$' $O/ray40.server.log | tail -n 6 | cut -c1-400)"
fi
kill -INT $server 2>/dev/null; for _ in $(seq 30); do kill -0 $server 2>/dev/null || break; sleep 2; done
kill -TERM $server 2>/dev/null; sleep 5; pkill -TERM -u "$USER" -f "sglang serve --model-type diffusion" 2>/dev/null; sleep 10
SCORE_PAGES=40 PATH=$OURPATH timeout 3600 uv run python runs/htr/moss_bench/score_sglang.py cuda > $O/scores40.log 2>&1 && log "scores, 40 pages: $(grep CER $O/scores40.log | tr '\n' ';')" || log "scores40 FAILED: $(tail -n 4 $O/scores40.log | cut -c1-400)"
log "finished (ray test); GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
sleep 30; tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
