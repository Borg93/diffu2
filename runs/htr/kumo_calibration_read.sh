#!/bin/bash
# 3 Dec: the reader on Kumo's calibration scans (CURATION F6, E68), so the reader's disagreement with the old label can
# be one of the quality predictor's columns. The 3,651 scans (/mnt/scratch/gabriel/htr/quality/calibration.parquet)
# lie in volumes the ground truth holds, which stage_pool.py leaves out of every pool, so no pool set holds them and the
# pool read never read them (3 Dec: none of their scans in any set; read_disagreement null for all 3,651 in scans.lance).
# Steps: (1) CPU: stage them as the pools are staged (kumo_calibration_stage.py: old label files and scans linked, the
# fold of each scan to cut; 3,386 cut at their fold, 56 single pages, 209 not read) and build the reader set with
# diffu-reader-set as pool_rest_build.sh does, but without --split-from-gt-test-lists (240 of the scans are on the
# truth's test lists; here they are only read, never trained on). (2) Pause the pool read. (3) Serve the pool read's
# reader (SERVE, as pool_rest_read.sh: parse-selftrain2 with its draft) on GPU 2 and read every page of the set into
# runs/htr/curate/pool_read/kumo_cal_vllm.jsonl with parse_vllm_pool_read.py (resumable: pages already in that file are
# skipped). (4) The disagreement per page (read_disagreement.py, CPU) into kumo_cal_disagreement.parquet; nothing is
# joined to any Lance table here. (5) The pool read started again.
#
#   tmux new -s gpu2 "bash runs/htr/kumo_calibration_read.sh"            waits until the pool read ends by itself
#   tmux new -s gpu2 "NOWAIT=1 bash runs/htr/kumo_calibration_read.sh"   starts now: pauses the pool read
#   then Job A in the same session without a restart between them:
#   tmux new -s gpu2 "NOWAIT=1 RESTART=0 bash runs/htr/kumo_calibration_read.sh; NOWAIT=1 bash runs/htr/rl_control.sh"
#   tmux new -s kumo "SERVER_URL=http://127.0.0.1:8012/v1 bash runs/htr/kumo_calibration_read.sh"
#                                    reads through a server that is already up (the pool read's own, the same reader):
#                                    nothing is paused, served or restarted; the two clients share its pages a second
# Environment: MARK_FILE + MARK_TEXT (wait for this line instead), RESTART (1), PORT (8013), K (the staging folder),
# SERVER_URL (a running server's /v1 address) with CLIENTS (requests in flight, 128).
# About 7,000 pages: about 16 minutes at the pool read's 7.4 pages a second, plus the server's start. GPU 2 only.
# Log: runs/htr/kumo_calibration_read.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/kumo_calibration_read.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
S=/mnt/scratch/gabriel/htr; K=${K:-$S/kumo_cal}; SET=${K}_nemotron/pages
O=runs/htr/curate/pool_read/kumo_cal_vllm.jsonl; PORT=${PORT:-8013}
SERVE=${SERVE:-/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1}

if [ ! -s ${K}_nemotron/BUILT ]; then
  log "staging the calibration scans (CPU) in $K"
  [ -s $K/scans.parquet ] || NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
    uv run python runs/htr/kumo_calibration_stage.py $K 2>&1 | grep -v -i warn | tee -a $LOG | tail -n 2
  [ -s $K/scans.parquet ] || { log "staging FAILED"; exit 1; }
  log "building the pages (CPU)"
  CUDA_VISIBLE_DEVICES="" nice -n 10 uv run diffu-reader-set --xml $K --model nemotron-parse --cuts $K/cuts.json --workers 20 --out $SET.jsonl 2>&1 | tail -n 3 | tee -a $LOG
  [ -s $SET.jsonl ] || { log "the set was not built"; exit 1; }
  wc -l < $SET.jsonl > ${K}_nemotron/BUILT
fi
log "set: $(cat ${K}_nemotron/BUILT) pages; read before: $(cat $O 2>/dev/null | wc -l)"

if [ -n "${SERVER_URL:-}" ]; then  # a server already up: the pool read's own, shared with it
  curl -sf $SERVER_URL/models > /dev/null || { log "no server answers at $SERVER_URL"; exit 1; }
  log "reading through the running server $SERVER_URL ($(curl -s $SERVER_URL/models | python3 -c "import sys,json;print(json.load(sys.stdin)['data'][0].get('root'))" 2>/dev/null))"
  for try in 1 2 3; do
    SET=$SET URLS=$SERVER_URL OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/verify/parse_vllm_pool_read.py $O ${CLIENTS:-128} 2>&1 | tee -a ${O%.jsonl}.log | tail -n 1 | tee -a $LOG
  done
  log "read: $(wc -l < $O) of $(cat ${K}_nemotron/BUILT) pages"
  [ -s $O ] && uv run --with rapidfuzz python runs/htr/curate/prototypes/read_disagreement.py $O ${O%_vllm.jsonl}_disagreement.parquet 2>&1 | tee -a $LOG
  log "finished (kumo calibration read, shared server)"; exit 0
fi

if [ "${NOWAIT:-0}" != 1 ]; then
  if [ -n "${MARK_FILE:-}" ]; then log "waiting for '$MARK_TEXT' in $MARK_FILE"; until grep -q "$MARK_TEXT" "$MARK_FILE" 2>/dev/null; do sleep 60; done
  else log "waiting for the pool read to end (tmux poolread)"; while tmux has-session -t =poolread 2>/dev/null; do sleep 60; done; fi
fi
log "pausing the pool read: pool_v5 $(wc -l < runs/htr/curate/pool_read/pool_v5_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 60
log "GPU 2: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"

if curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null; then log "port $PORT already answers: set PORT to a free one"; exit 1; fi
log "serving $SERVE on port $PORT (log runs/htr/kumo_calibration_serve.log)"
GPU=2 PORT=$PORT FRACTION=0.85 SEQS=128 DRAFT=16 bash runs/htr/parse_serve.sh $SERVE > runs/htr/kumo_calibration_serve.log 2>&1 &
SERVER=$!
for _ in $(seq 240); do
  curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null && break
  kill -0 $SERVER 2> /dev/null || break
  sleep 5
done
if curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null; then
  for try in 1 2 3; do  # a page whose request failed stays unread; the next try takes it
    SET=$SET URLS=http://127.0.0.1:$PORT/v1 OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/verify/parse_vllm_pool_read.py $O 128 2>&1 | tee -a ${O%.jsonl}.log | tail -n 1 | tee -a $LOG
  done
  log "read: $(wc -l < $O) of $(cat ${K}_nemotron/BUILT) pages"
else log "no server: $(tail -n 3 runs/htr/kumo_calibration_serve.log | cut -c1-300)"; fi
kill $SERVER 2> /dev/null; wait $SERVER 2> /dev/null

[ -s $O ] && uv run --with rapidfuzz python runs/htr/curate/prototypes/read_disagreement.py $O ${O%_vllm.jsonl}_disagreement.parquet 2>&1 | tee -a $LOG
if [ "${RESTART:-1}" = 1 ]; then
  sleep 30; tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
  tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"
  log "pool read started again"
else log "the pool read is not started again (RESTART=0)"; fi
