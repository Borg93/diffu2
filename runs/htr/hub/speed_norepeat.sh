#!/bin/bash
# 11 Dec (CURATION E98): what the no-repeat rule costs in speed. The published reader in vLLM on the 200 test pages,
# the card's request against the rule's (NOREPEAT=10 server, repetition penalty 1.0, no repetition_detection), without
# and with the DFlash2 draft (16 tokens), 1 / 8 / 64 pages in flight: twelve rows, a fresh server for each (vLLM keeps
# processed images), speed_all.sh's server settings. GPU 2 must be quiet: it waits until no process computes on it.
# Then the CER of every read (stop_score.py). A row whose reads file is there is not run again.
#   bash runs/htr/hub/speed_norepeat.sh      Results: /mnt/scratch/gabriel/htr/speed_norepeat/{results.jsonl,cer.txt}
cd /home/gabriel/Desktop/diffu2 || exit 1
O=${OUT:-/mnt/scratch/gabriel/htr/speed_norepeat}; R=$O/results.jsonl; mkdir -p $O
READER=/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader; PAGES=runs/htr/test_read_old_pipeline/images
WARM=/mnt/scratch/gabriel/htr/speed_1208/warm
NEW='{"repetition_penalty": 1.0, "repetition_detection": null, "max_tokens": 4000}'
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/speed.log; }
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 2)
while [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" -gt 0 ]; do
  log "GPU 2 is in use: waiting for a quiet card"; sleep 120
done
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
for draft in 0 16; do
  for rule in card norepeat; do
    for c in 1 8 64; do
      reads=$O/reads_${rule}_draft${draft}_c$c.jsonl
      [ -s $reads ] && continue
      if [ $rule = norepeat ]; then nr=10; request=$NEW; else nr=0; request='{}'; fi
      tmux kill-window -t htr:speedsrv 2>/dev/null; sleep 5
      tmux new-window -d -t htr -n speedsrv "GPU=2 PORT=8013 FRACTION=0.85 SEQS=128 DRAFT=$draft NOREPEAT=$nr bash runs/htr/parse_serve.sh $READER 2>&1 | tee $O/serve_${rule}_draft${draft}_c$c.log"
      until curl -s -m 2 http://127.0.0.1:8013/v1/models > /dev/null 2>&1; do
        sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x speedsrv || { log "FAILED server rule=$rule draft=$draft"; exit 1; }
      done
      line=$(REQUEST="$request" OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8013/v1 $PAGES $reads $c $WARM 2>>$O/bench.err | tail -n 1)
      echo "{\"rule\": \"$rule\", \"draft\": $draft, ${line#\{}" | tee -a $R
      curl -s http://127.0.0.1:8013/metrics | grep -E '^vllm:spec_decode_num_(accepted|draft)_tokens_total|^vllm:spec_decode_num_drafts_total' > $O/spec_${rule}_draft${draft}_c$c.txt
      tmux kill-window -t htr:speedsrv
    done
  done
done
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/hub/stop_score.py $O > $O/cer.txt 2>&1
log "finished: $R, $O/cer.txt"
