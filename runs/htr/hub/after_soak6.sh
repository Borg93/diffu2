#!/bin/bash
# CURATION E99 (11 Dec): FP8 encoder attention against bf16 token by token (trace_compare.py: vLLM's trace replay),
# behind after_soak5.sh on GPU 0. vLLM main, registered attention class (ENC_FA4=4), compiled encoder, no draft, no
# no-repeat rule (trace replay refuses logit masks), one page in flight, the 200 test pages:
#   A  FlashAttention 4: read freely (a_free), then its own tokens forced again (a_replay: the floor, should be ~0)
#   B  cuDNN FP8 with the scales of after_soak3.sh: A's tokens forced (b_replay)
# then the two diffs. The card is another user's: the same guard as speed_norepeat.sh (their process appears: our
# server is stopped at once, exit 3).
#   bash runs/htr/hub/after_soak6.sh      Results: /mnt/scratch/gabriel/htr/after_soak6/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak6; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
TEST=runs/htr/test_read_old_pipeline/images; SCALES=$S/after_soak3/fp8_scales_pool.json; READER=$S/hub_stage_1211/reader_fastproc
GPU=${GPU:-0}; PORT=${PORT:-8013}; WIN=${WIN:-speedsrv}; URL=http://127.0.0.1:$PORT  # IGNORE_PID: a paused process of ours on the card
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/summary.txt; }
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
others() {
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
give_back() { tmux kill-window -t htr:=$WIN 2>/dev/null; log "another user's process is on GPU $GPU: our server stopped, the run ends here"; exit 3; }
serve() {  # serve NAME EXTRA
  # the last server is closed before the wait for a quiet card (21:33: the wait came first and never ended)
  tmux kill-window -t htr:=$WIN 2>/dev/null; sleep 15
  while [ "$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | grep -c -v -w "${IGNORE_PID:-none}")" -gt 0 ]; do log "GPU $GPU is in use: waiting for a quiet card"; sleep 120; done
  tmux new-window -d -t htr -n $WIN "GPU=$GPU BORROWED=1 PORT=$PORT FRACTION=0.5 SEQS=128 DRAFT=0 NOREPEAT=0 COMPILE_ENC=1 ENC_FA4=4 EXTRA='--enable-scale-out --enable-trace-replay $2' VENV=$M FA4_CODE= MMCACHE=0 bash runs/htr/parse_serve.sh $READER 2>&1 | tee $O/serve_$1.log"
  until curl -s -m 2 $URL/v1/models > /dev/null 2>&1; do
    sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x $WIN || { log "FAILED server $1: $(grep -h 'Error' $O/serve_$1.log | tail -n 1 | cut -c1-240)"; exit 1; }
    [ -n "$(others)" ] && give_back
  done
}
client() {  # client NAME ARGS...
  name=$1; shift
  OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/trace_compare.py "$@" > $O/$name.log 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do [ -n "$(others)" ] && { kill $pid 2>/dev/null; give_back; }; sleep 5; done
  wait $pid || { log "FAILED $name: $(tail -n 2 $O/$name.log | tr '\n' ' ' | cut -c1-400)"; tmux kill-window -t htr:=$WIN 2>/dev/null; exit 1; }
  log "$name: $(tail -n 1 $O/$name.log)"
}
[ -s $SCALES ] || { log "no scale file: nothing to compare"; exit 1; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
serve a ""
client a_free free $URL $TEST $O/a_free.jsonl
client a_replay replay $URL $TEST $O/a_free.jsonl $O/a_replay.jsonl
serve b "--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $SCALES"
client b_replay replay $URL $TEST $O/a_free.jsonl $O/b_replay.jsonl
# 21:05: FP8 weights for the encoder's linear layers alone (c) and with FP8 attention (d), after_soak4.sh's finding
LIN8='--quantization-config {"targets":{"*model_encoder.encoder.layer.*":"fp8_per_tensor"}}'
serve c "$LIN8"
client c_replay replay $URL $TEST $O/a_free.jsonl $O/c_replay.jsonl
serve d "$LIN8 --mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $SCALES"
client d_replay replay $URL $TEST $O/a_free.jsonl $O/d_replay.jsonl
tmux kill-window -t htr:=$WIN 2>/dev/null
for pair in "a_free a_replay" "a_free b_replay" "a_free c_replay" "a_free d_replay"; do
  set -- $pair; echo "== A: $1, B: $2" | tee -a $O/summary.txt
  uv run --with httpx python runs/htr/hub/trace_compare.py diff $O/$1.jsonl $O/$2.jsonl 2>&1 | tee -a $O/summary.txt
done
log "after_soak6 finished"
