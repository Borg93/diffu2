#!/bin/bash
# 8 Dec (Gabriel: "allowed to stop both gpu 2 and gpu1 to measure actually speed with dflash2 and vllm"): the
# published reader against the old pipeline, speed on the 200 test pages, one job at a time on GPU 2, with GPU 1's
# Jev and GPU 2's pool re-read stopped so the card and the CPUs are quiet.
#   1. YOLO + Swedish Lion TrOCR (htrflow 0.2.6, its batch sizes 8 / 16 / 32), the whole run timed
#   2. the reader in vLLM without a draft, 1 / 8 / 64 / 128 pages in flight
#   3. the same with the DFlash2 draft (16 tokens)
#   bash runs/htr/hub/speed_all.sh      (tmux speed)        Results: /mnt/scratch/gabriel/htr/speed_1208/
cd /home/gabriel/Desktop/diffu2 || exit 1
O=/mnt/scratch/gabriel/htr/speed_1208; R=$O/results.jsonl; mkdir -p $O
READER=/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader; PAGES=runs/htr/test_read_old_pipeline/images
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/speed.log; }
S=/mnt/scratch/gabriel
export UV_CACHE_DIR=$S/uv-cache-htrflow HF_HUB_CACHE=$S/models/hf_hub HF_HUB_DISABLE_IMPLICIT_TOKEN=1 YOLO_CONFIG_DIR=$S/uv-cache-htrflow/ultralytics

[ "${SKIP_OLD:-0}" = 1 ] || {
log "old pipeline (Lion) on GPU 2"
sed "s#/home/gabriel/Desktop/diffu2/runs/htr/test_read_old_pipeline/lion#$O/lion#" runs/htr/test_read_old_pipeline/lion.yaml > $O/lion.yaml
a=$(date +%s.%N)
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 uvx --from htrflow==0.2.6 htrflow pipeline $O/lion.yaml $PAGES --logfile $O/lion.log --batch-output 25 > $O/lion.out 2>&1
b=$(date +%s.%N)
echo "{\"reader\": \"old pipeline (YOLO + Lion TrOCR)\", \"pages\": $(ls $PAGES | wc -l), \"wall_s\": $(echo "$b - $a" | bc), \"exit\": 0}" | tee -a $R
log "old pipeline done: $(echo "$b - $a" | bc) s"

}

# A fresh server for every load level: vLLM keeps processed images (mm-processor cache), so a page sent twice to one
# server is read faster the second time (first try, 8 Dec 14:28: 64 and 128 in flight came out identical).
for draft in 0 16; do
  for c in 1 8 64 128; do
    tmux kill-window -t htr:speedsrv 2>/dev/null; sleep 5
    tmux new-window -d -t htr -n speedsrv "GPU=2 PORT=8013 FRACTION=0.85 SEQS=128 DRAFT=$draft bash runs/htr/parse_serve.sh $READER 2>&1 | tee $O/serve_draft${draft}_c$c.log"
    until curl -s -m 2 http://127.0.0.1:8013/v1/models > /dev/null 2>&1; do sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x speedsrv || { log "FAILED server draft=$draft"; exit 1; }; done
    line=$(OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8013/v1 $PAGES $O/reads_draft${draft}_c$c.jsonl $c $O/warm 2>>$O/bench.err | tail -n 1)
    echo "{\"reader\": \"published, vLLM, draft $draft\", ${line#\{}" | tee -a $R
    curl -s http://127.0.0.1:8013/metrics | grep -E '^vllm:spec_decode_num_(accepted|draft)_tokens_total|^vllm:spec_decode_num_drafts_total' > $O/spec_draft${draft}_c$c.txt
    tmux kill-window -t htr:speedsrv
  done
done
log "finished"
