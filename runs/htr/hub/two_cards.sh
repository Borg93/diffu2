#!/bin/bash
# CURATION E99 (12 Dec, Gabriel's yes to a second card for a test window): two servers behind one Ray Data feed, the
# production's shape. A server on GPU 0 and one on GPU 2, each as parse_serve.sh starts it by default, 128 pages in
# flight at each, pages sent by ray_read.py (one actor, a window per server). Rounds in turn: GPU 0 alone, both cards.
# GPU 2's training is paused for it: run through gpu2_parallel.sh, which pauses and continues it:
#   bash runs/htr/hub/gpu2_parallel.sh PGID two_cards      Results: /mnt/scratch/gabriel/htr/two_cards/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/two_cards; mkdir -p $O; READER=$S/hub_stage_1211/reader_fastproc
PAGES=${PAGES:-$S/soak_pages_2000}; WARM=$S/speed_1208/warm
NEW='{"repetition_penalty": 1.0, "repetition_detection": null, "max_tokens": 4000}'
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/two_cards.log; }
serve() {  # serve GPU PORT WINDOW
  tmux kill-window -t htr:=$3 2>/dev/null; sleep 10
  tmux new-window -d -t htr -n $3 "GPU=$1 BORROWED=1 PORT=$2 FRACTION=0.5 SEQS=128 DRAFT=16 bash runs/htr/parse_serve.sh $READER 2>&1 | tee $O/serve_gpu$1.log"
}
ready() { until curl -s -m 2 http://127.0.0.1:$1/v1/models > /dev/null 2>&1; do sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x $2 || { log "FAILED server $2"; exit 1; }; done; }
others0() {  # another user's process on GPU 0
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
stop() { tmux kill-window -t htr:=duo0 2>/dev/null; tmux kill-window -t htr:=duo2 2>/dev/null; }
read_pages() {  # read_pages NAME URLS
  nvidia-smi --query-gpu=index,utilization.gpu,power.draw --format=csv,noheader -l 5 -i 0,2 > $O/$1.gpu.csv & smi=$!
  REQUEST="$NEW" OMP_NUM_THREADS=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with httpx python runs/htr/hub/ray_read.py $2 $PAGES $O/$1.jsonl 128 $WARM > $O/$1.line.txt 2>>$O/client.err & client=$!
  while kill -0 $client 2>/dev/null; do [ -n "$(others0)" ] && { kill $client $smi 2>/dev/null; stop; log "another user's process is on GPU 0: stopped"; exit 3; }; sleep 5; done
  wait $client; code=$?; kill $smi 2>/dev/null
  util() { grep "^$1," $O/$2.gpu.csv | awk -F', ' '{u += $2; w += $3; n++} END {if (n) printf "GPU %s: %.0f %% and %.0f W in the mean of %d samples", "'$1'", u / n, w / n, n}'; }
  echo "$1: exit $code $(tail -n 1 $O/$1.line.txt | grep -o '"pages": [0-9]*\|"wall_s": [0-9.]*\|"pages_per_s": [0-9.]*\|"not_stopped": [0-9]*' | tr '\n' ' ') | $(util 0 $1) | $(util 2 $1)" | tee -a $O/summary.txt
}
trap stop EXIT
for r in 1 2; do
  serve 0 8013 duo0; ready 8013 duo0
  read_pages one_$r http://127.0.0.1:8013/v1
  serve 0 8013 duo0; serve 2 8015 duo2; ready 8013 duo0; ready 8015 duo2   # both fresh: no server has seen the pages
  read_pages two_$r http://127.0.0.1:8013/v1,http://127.0.0.1:8015/v1
  stop; sleep 10
done
log "finished"; echo "two_cards finished $(date '+%F %T')" | tee -a $O/summary.txt
