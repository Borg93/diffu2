#!/bin/bash
# 3 Dec: Jev's engine timed on a quiet GPU 2 (CURATION E79). Jev scored the pool at 1.2 scans a second (62 lines), so
# every scan's lines (155 million) would take 29 days. Which part of that is the engine's? Five settings on the same
# 8,272 lines of 166 calibration scans, cut and drawn beforehand (jev_speed.py prepare), each a fresh vLLM:
#   asis            as diffu_htr_train.jev.score runs it (one thread prepares the prompts, vLLM's defaults)
#   threads8        8 threads prepare the prompts (renderer_num_workers; the processor cache off, as vLLM asks)
#   threads8_big    and 65,536 tokens a step for 16,384
#   threads8_small  and the image floor at 4,096 pixels for 65,536 (fewer tokens: are the scores the same?)
#   procs4          four engines at once on the card, each with 4 threads
# The card's share of busy time is sampled during each. The pool read and the no-label read are paused for it and
# started again at the end, whatever happens.
#   tmux new -d -s quant "bash runs/htr/jev_speed_gpu.sh"        Log: runs/htr/jev_speed.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/jev_speed.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
O=/mnt/scratch/gabriel/htr/jev_speed; PY=packages/htr_train/envs/vllm/.venv/bin/python; R=runs/htr/curate/prototypes/jev_speed.py
gpu() { nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i 2 | tr -d '\n'; }
finish() {
  pkill -f "jev_speed.py run" 2>/dev/null; sleep 5
  log "finished (Jev's speed check); card $(gpu)"
  sleep 15; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux has-session -t =poolread 2>/dev/null || tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
  tmux has-session -t =nolabel 2>/dev/null || tmux new-session -d -s nolabel "NOWAIT=1 bash runs/htr/nolabel_read.sh"
}
[ -f $O/prompts.pkl ] || { log "no prompts in $O: run jev_speed.py prepare first; nothing paused"; exit 1; }
trap finish EXIT
log "Jev's speed check: pausing the no-label read ($(cat runs/htr/curate/pool_read/nolabel_v1_vllm.jsonl 2>/dev/null | wc -l) pages) and the pool read (pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages)"
tmux kill-session -t =nolabel 2>/dev/null; sleep 2
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 30
for _ in $(seq 36); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2)" -lt 2000 ] && break; sleep 5; done
log "card $(gpu)"
one() {
  local tag=$1; shift
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 900 $PY $R run $O "$tag" "$@" > "$O/$tag.log" 2>&1
  local status=$?
  log "$tag (exit $status): $(grep -a '^RESULT' "$O/$tag.log" | tail -n 1 | cut -c8-700)$([ $status = 0 ] || grep -a -v '^$' "$O/$tag.log" | tail -n 3 | cut -c1-300 | tr '\n' ' ')"
}
one asis --renderer 1
one threads8 --renderer 8 --cache-gb 0
one threads8_big --renderer 8 --cache-gb 0 --batched-tokens 65536
one threads8_small --renderer 8 --cache-gb 0 --min-pixels 4096
# four engines at once: each warms up, then all are let go together
rm -f $O/go
for k in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 900 $PY $R run $O procs4_$k --renderer 4 --cache-gb 0 --memory 0.2 --go $O/go > $O/procs4_$k.log 2>&1 &
done
for _ in $(seq 150); do [ "$(grep -a -l '^READY' $O/procs4_?.log 2>/dev/null | wc -l)" = 4 ] && break; sleep 2; done
log "procs4: $(grep -a -l '^READY' $O/procs4_?.log 2>/dev/null | wc -l) of 4 engines ready; card $(gpu)"
touch $O/go; wait
for k in 0 1 2 3; do log "procs4_$k: $(grep -a '^RESULT' $O/procs4_$k.log | tail -n 1 | cut -c8-400)"; done
log "procs4 together: $($PY - <<'PYEOF'
import json, pathlib
o = pathlib.Path("/mnt/scratch/gabriel/htr/jev_speed"); runs = [json.loads(p.read_text()) for p in sorted(o.glob("procs4_?.json"))]
if runs:
    lines = sum(len(r["scores"]) for r in runs); span = max(r["end"] for r in runs) - min(r["start"] for r in runs)
    print(f"{len(runs)} engines, {lines} lines in {span:.1f} s = {lines / span:.0f} lines a second")
PYEOF
)"
log "scores compared: $($PY $R compare $O asis threads8 threads8_big threads8_small procs4_0 2>&1 | grep -a ' against ' | tr '\n' '|' | cut -c1-2400)"
