#!/bin/bash
# CURATION E98/E99: the reader's speed measured with vLLM's own benchmark, as the vllm-skills' vllm-bench-serve skill
# and docs/benchmarking/cli.md (at our commit fa3b9d137) prescribe: `vllm bench serve` with the custom_image dataset
# (our 200 test pages, sent as data URLs), N pages in flight. It reports what our speed_bench.py cannot: time to the
# first token (image loading, preprocessing, encoder, queue) apart from time per output token (decoding).
#   GPU=0 NAME=plugin NOREPEAT=10 DRAFT=0 CONC="1 8 64" bash runs/htr/hub/bench_serve.sh
#   NAME: label of the arm. NOREPEAT, DRAFT: parse_serve.sh's. EXTRA: more server options. PENALTY (1.0), BODY (JSON
#   merged into every request; default keeps special tokens). READER: model folder. OUT: result folder.
#   FP8: parse_serve.sh's (unset: its default; 0: no FP8). OMP: the server's OMP_NUM_THREADS (4). SERVER_ENV: more environment for the server, as VAR=value words.
# A fresh server for each row (vLLM caches processed images); 9 other pages are read first as warm-up, untimed.
# GPU 0 or 1 is another person's card, borrowed while idle: every 5 s the script looks for another user's process
# on it and, when one is there, stops our server at once and exits 3.
cd /home/gabriel/Desktop/diffu2 || exit 1
O=${OUT:-/mnt/scratch/gabriel/htr/bench_serve}; mkdir -p $O
GPU=${GPU:-2}; if [ "$GPU" = 2 ]; then BORROWED=0; FRACTION=${FRACTION:-0.85}; else BORROWED=1; FRACTION=${FRACTION:-0.5}; fi
NAME=${NAME:-plugin}; NOREPEAT=${NOREPEAT:-10}; DRAFT=${DRAFT:-0}; PENALTY=${PENALTY:-1.0}; PORT=8014
BODY=${BODY:-'{"skip_special_tokens": false}'}
READER=${READER:-/mnt/scratch/gabriel/htr/hub_stage_1211/reader_fastproc}; WARM=/mnt/scratch/gabriel/htr/speed_1208/warm
V=/mnt/scratch/gabriel/envs/vllm_main/bin; [ -x $V/vllm ] || V=packages/htr_train/envs/vllm/.venv/bin  # the environment the launcher serves from
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/bench.log; }
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
others() {  # processes on the card that are not ours
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
give_back() { tmux kill-window -t htr:=benchsrv 2>/dev/null; log "another user's process is on GPU $GPU: our server stopped, the run ends here"; exit 3; }
[ $BORROWED = 1 ] && [ -n "$(others)" ] && { log "GPU $GPU is in use by another user: not started"; exit 2; }
for _ in $(seq 1 24); do  # a server of ours from the row before may still be leaving the card
  [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" = 0 ] && break; sleep 5
done
[ $BORROWED = 1 ] && [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" -gt 0 ] && { log "GPU $GPU is in use: not started"; exit 2; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
# the dataset: one row a test page, the reader's task prompt and the image's path
[ -s $O/pages.jsonl ] || python3 -c "
import json, pathlib, sys
for f in sorted(pathlib.Path('runs/htr/test_read_old_pipeline/images').resolve().glob('*.jpg')):
    print(json.dumps({'prompt': '</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>', 'image_files': [str(f)]}))" > $O/pages.jsonl
for c in ${CONC:-1 8 64}; do
  row=${NAME}_draft${DRAFT}_c$c
  [ -s $O/$row.json ] && continue
  tmux kill-window -t htr:=benchsrv 2>/dev/null; sleep 5
  tmux new-window -d -t htr -n benchsrv "GPU=$GPU BORROWED=$BORROWED PORT=$PORT FRACTION=$FRACTION SEQS=128 DRAFT=$DRAFT NOREPEAT=$NOREPEAT OMP=${OMP:-4} ${FP8:+FP8=$FP8} ${SERVER_ENV:-} EXTRA='${EXTRA:-}' bash runs/htr/parse_serve.sh $READER 2>&1 | tee $O/serve_$row.log"
  until curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; do
    sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x benchsrv || { log "FAILED server $row (see $O/serve_$row.log)"; exit 1; }
    [ $BORROWED = 1 ] && [ -n "$(others)" ] && give_back
  done
  REQUEST="{\"repetition_penalty\": $PENALTY, \"repetition_detection\": null, \"max_tokens\": 4000}" OMP_NUM_THREADS=1 uv run -q --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:$PORT/v1 $WARM $O/warm_$row.jsonl $c > /dev/null 2>>$O/bench.err
  OMP_NUM_THREADS=1 $V/vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --host 127.0.0.1 --port $PORT --model $READER --served-model-name nemotron-parse --trust-remote-code \
    --dataset-name custom_image --dataset-path $O/pages.jsonl --custom-ensure-client-side-data --custom-output-len 4000 --disable-shuffle \
    --num-prompts ${PROMPTS:-200} --max-concurrency $c --temperature 0 --top-k 1 --repetition-penalty $PENALTY --extra-body "$BODY" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --save-detailed --result-dir $O --result-filename $row.json \
    --disable-tqdm ${BENCH_EXTRA:-} > $O/bench_$row.txt 2>&1 & bench=$!
  while kill -0 $bench 2>/dev/null; do
    [ $BORROWED = 1 ] && [ -n "$(others)" ] && { kill $bench 2>/dev/null; give_back; }
    sleep 5
  done
  wait $bench || { log "FAILED bench $row (see $O/bench_$row.txt)"; tmux kill-window -t htr:=benchsrv; exit 1; }
  curl -s http://127.0.0.1:$PORT/metrics > $O/metrics_$row.txt
  log "done $row: $(grep -E 'Request throughput|Output token throughput|Median TTFT|Median TPOT' $O/bench_$row.txt | sed 's/  */ /g' | tr '\n' ';')"
done
tmux kill-window -t htr:=benchsrv 2>/dev/null
log "finished $NAME draft $DRAFT"
