#!/bin/bash
# CURATION E99 (11 Dec, Gabriel: 5 million pages will be read in batch; is the GPU fully used?): a long read in the
# production's shape on a borrowed GPU 0. LIMIT (100,000) pages of pool_v5, a random sample (the client shuffles with
# seed 0), CONC (128) in flight, through parse_serve.sh as it now starts by default (compiled encoder, FlashAttention 4
# with the newer kernel code, draft 16, no-repeat rule), while GPU 0's utilization, power, clock and memory are logged
# every 5 s. Every 20 s it looks for another user's process on the card: when one is there, the server is stopped at
# once and the run ends (rows read so far are kept; started again it goes on where it stopped).
#   bash runs/htr/hub/prod_soak.sh      Results: /mnt/scratch/gabriel/htr/prod_soak/{reads.jsonl,gpu.csv,soak.log}
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=${OUT:-$S/prod_soak}; mkdir -p $O; GPU=0; PORT=8014
LIMIT=${LIMIT:-100000}; CONC=${CONC:-128}; READER=${READER:-$S/hub_stage_1211/reader_fastproc}
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/soak.log; }
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
others() {
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
[ -n "$(others)" ] && { log "GPU $GPU is in use by another user: not started"; exit 3; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux new-window -d -t htr -n soaksrv "GPU=$GPU BORROWED=1 PORT=$PORT FRACTION=0.85 SEQS=128 DRAFT=16 bash runs/htr/parse_serve.sh $READER > $O/serve.log 2>&1"
until curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; do
  sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x soaksrv || { log "FAILED server"; exit 1; }
done
log "server up: $LIMIT pages of pool_v5, $CONC in flight"
nvidia-smi -i $GPU --query-gpu=timestamp,utilization.gpu,power.draw,clocks.gr,memory.used,temperature.gpu --format=csv,noheader,nounits -l 5 >> $O/gpu.csv &
SMI=$!
SET=$S/pool_v5_nemotron/pages URLS=http://127.0.0.1:$PORT/v1 uv run -q --with httpx python runs/htr/verify/parse_vllm_pool_read.py $O/reads.jsonl $CONC $LIMIT > $O/client.log 2>&1 &
CLIENT=$!
while kill -0 $CLIENT 2>/dev/null; do
  if [ -n "$(others)" ]; then kill $CLIENT; tmux kill-window -t htr:=soaksrv; kill $SMI; log "another user's process is on GPU $GPU: our server stopped at $(wc -l < $O/reads.jsonl) pages"; exit 3; fi
  tmux list-windows -t htr -F '#W' | grep -q -x soaksrv || { kill $CLIENT $SMI; log "FAILED: the server went away at $(wc -l < $O/reads.jsonl) pages"; exit 1; }
  sleep 20
done
curl -s http://127.0.0.1:$PORT/metrics > $O/metrics_end.txt
kill $SMI; tmux kill-window -t htr:=soaksrv
log "finished: $(wc -l < $O/reads.jsonl) pages read"
