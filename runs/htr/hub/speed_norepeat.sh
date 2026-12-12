#!/bin/bash
# 11 Dec (CURATION E98): what the no-repeat rule costs in speed. The published reader in vLLM on the 200 test pages,
# the card's request against the rule's (NOREPEAT=10 server, repetition penalty 1.0, no repetition_detection), without
# and with the DFlash2 draft (16 tokens), 1 / 8 / 64 pages in flight: twelve rows, a fresh server for each (vLLM keeps
# processed images), speed_all.sh's server settings. The card must be quiet: it waits until no process computes on it.
# GPU=0 (11 Dec, Gabriel: "So why not use gpu0? To measure?"): a card of other people's, borrowed while it is idle.
# Then every 20 seconds it looks for another user's process on the card and, when one is there, stops our server at
# once and exits 3 (rows read so far are kept; start it again later, there or on GPU 2). On a borrowed card the
# server takes half the memory (FRACTION 0.5), on GPU 2 speed_all.sh's 0.85.
# COMPILE_ENC, ENC_FA4, FP8, VENV, EXTRA: parse_serve.sh's; unset, the server starts with the launcher's defaults.
# ENVX: more environment for the server, as VAR=value words (11 Dec: VLLM_GPU_SYNC_CHECK=warn, ATTN='{...}').
# CLIENT=ray_read: the pages are sent by Ray Data (ray_read.py, the production's shape) instead of speed_bench.py.
# Then the CER of every read (stop_score.py). A row whose reads file is there is not run again.
#   bash runs/htr/hub/speed_norepeat.sh      Results: /mnt/scratch/gabriel/htr/speed_norepeat/{results.jsonl,cer.txt}
cd /home/gabriel/Desktop/diffu2 || exit 1
O=${OUT:-/mnt/scratch/gabriel/htr/speed_norepeat}; R=$O/results.jsonl; mkdir -p $O
GPU=${GPU:-2}; if [ "$GPU" = 2 ]; then BORROWED=0; FRACTION=${FRACTION:-0.85}; else BORROWED=1; FRACTION=${FRACTION:-0.5}; fi
READER=${READER:-/mnt/scratch/gabriel/htr/hub_stage_1211/reader_fastproc}  # the Hub repository as it is now (the 9 Dec draft, the 11 Dec processor, the FP8 scales)
PAGES=${PAGES:-runs/htr/test_read_old_pipeline/images}  # another folder of page images: a soak (its CER lines then say nothing)
WARM=/mnt/scratch/gabriel/htr/speed_1208/warm
NEW='{"repetition_penalty": 1.0, "repetition_detection": null, "max_tokens": 4000}'
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/speed.log; }
# PORT, WIN: the server's port and tmux window (another pair lets a second queue run beside this one on another card).
# IGNORE_PID: a process of ours on the card that is paused (SIGSTOP) for the run and so does not count as use.
PORT=${PORT:-8013}; WIN=${WIN:-speedsrv}
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
others() {  # processes on the card that are not ours
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
give_back() { tmux kill-window -t htr:=$WIN 2>/dev/null; log "another user's process is on GPU $GPU: our server stopped, the run ends here"; exit 3; }
# QUIET=0: do not wait for a quiet card (a read that is not a measurement: fp8_calibrate.sh beside another job).
while [ "${QUIET:-1}" = 1 ] && [ "$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | grep -c -v -w "${IGNORE_PID:-none}")" -gt 0 ]; do
  log "GPU $GPU is in use: waiting for a quiet card"; sleep 120
done
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
for draft in ${DRAFTS:-0 16}; do
  for rule in ${RULES:-card norepeat}; do
    for c in ${CONCS:-1 8 64}; do
      reads=$O/reads_${rule}_draft${draft}_c$c.jsonl
      [ -s $reads ] && continue
      if [ $rule = norepeat ]; then nr=10; request=$NEW; else nr=0; request='{}'; fi
      tmux kill-window -t htr:=$WIN 2>/dev/null; sleep 5
      tmux new-window -d -t htr -n $WIN "GPU=$GPU BORROWED=$BORROWED PORT=$PORT FRACTION=$FRACTION SEQS=128 DRAFT=$draft NOREPEAT=$nr ${COMPILE_ENC:+COMPILE_ENC=$COMPILE_ENC} ${ENC_FA4:+ENC_FA4=$ENC_FA4} ${FP8:+FP8=$FP8} EXTRA='${EXTRA:-}' ${VENV:+VENV=$VENV} MMCACHE=${MMCACHE:-0} ${ENVX:-} bash runs/htr/parse_serve.sh $READER 2>&1 | tee $O/serve_${rule}_draft${draft}_c$c.log"
      until curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; do
        sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x $WIN || { log "FAILED server rule=$rule draft=$draft"; exit 1; }
        [ $BORROWED = 1 ] && [ -n "$(others)" ] && give_back
      done
      REQUEST="$request" OMP_NUM_THREADS=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with httpx python runs/htr/hub/${CLIENT:-speed_bench}.py http://127.0.0.1:$PORT/v1 $PAGES $reads.part $c $WARM > $O/line.txt 2>>$O/bench.err & bench=$!
      while kill -0 $bench 2>/dev/null; do
        [ $BORROWED = 1 ] && [ -n "$(others)" ] && { kill $bench 2>/dev/null; give_back; }
        sleep 5
      done
      wait $bench || { log "FAILED read rule=$rule draft=$draft c=$c (see $O/bench.err)"; tmux kill-window -t htr:=$WIN; exit 1; }
      mv $reads.part $reads; line=$(tail -n 1 $O/line.txt)
      echo "{\"gpu\": $GPU, \"rule\": \"$rule\", \"draft\": $draft, ${line#\{}" | tee -a $R
      curl -s http://127.0.0.1:$PORT/metrics | grep -E '^vllm:spec_decode_num_(accepted|draft)_tokens_total|^vllm:spec_decode_num_drafts_total' > $O/spec_${rule}_draft${draft}_c$c.txt
      tmux kill-window -t htr:=$WIN
    done
  done
done
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/hub/stop_score.py $O > $O/cer.txt 2>&1
log "finished: $R, $O/cer.txt"
