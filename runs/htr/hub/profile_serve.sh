#!/bin/bash
# CURATION E99: a torch-profiler trace of the served reader, as docs/contributing/profiling.md (vLLM fa3b9d137)
# prescribes: a server started with --profiler-config, /start_profile, a few pages one at a time, /stop_profile.
# Profiling slows the server: the trace says where time goes, not how fast the reader is.
#   GPU=0 NAME=plugin NOREPEAT=10 DRAFT=0 PAGES=3 bash runs/htr/hub/profile_serve.sh
# VENV, COMPILE_ENC, ENC_FA4, FP8, ENVX and XEXTRA (more server options) go to parse_serve.sh as in
# speed_norepeat.sh. On a card of other people's (GPU 0, 1) their process appearing stops our server at once (exit 3).
# SRC: the folder the PAGES pages are taken from (default: the test pages; pool pages for a profile under the
# production's load). Read the traces with runs/htr/hub/trace_kernels.py.
# Output: $OUT/prof_$NAME/ (rank0.profiler_out.txt: the table of GPU time by kernel; *.pt.trace.json.gz for Perfetto).
cd /home/gabriel/Desktop/diffu2 || exit 1
O=${OUT:-/mnt/scratch/gabriel/htr/bench_serve}; NAME=${NAME:-plugin}; GPU=${GPU:-2}; PORT=8014; D=$O/prof_$NAME; mkdir -p $D
if [ "$GPU" = 2 ]; then BORROWED=0; else BORROWED=1; fi
READER=${READER:-/mnt/scratch/gabriel/htr/hub_stage_1211/reader_fastproc}; WARM=/mnt/scratch/gabriel/htr/speed_1208/warm
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
for _ in $(seq 1 12); do [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" = 0 ] && break; sleep 5; done
[ $BORROWED = 1 ] && [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" -gt 0 ] && { echo "GPU $GPU is in use: not started"; exit 2; }
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr
tmux kill-window -t htr:=benchsrv 2>/dev/null
EXTRA="--profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"$D\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true} ${XEXTRA:-}"
others() {  # processes on the card that are not ours
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' '); [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
guarded() {  # run a command; on a borrowed card stop our server when another user's process appears
  "$@" & job=$!
  while kill -0 $job 2>/dev/null; do
    [ $BORROWED = 1 ] && [ -n "$(others)" ] && { kill $job 2>/dev/null; tmux kill-window -t htr:=benchsrv 2>/dev/null; echo "another user's process is on GPU $GPU: our server stopped"; exit 3; }
    sleep 3
  done
  wait $job
}
tmux new-window -d -t htr -n benchsrv "GPU=$GPU BORROWED=$BORROWED PORT=$PORT FRACTION=${FRACTION:-0.5} SEQS=128 DRAFT=${DRAFT:-0} NOREPEAT=${NOREPEAT:-10} EXTRA='$EXTRA' VENV=${VENV:-} COMPILE_ENC=${COMPILE_ENC:-} ENC_FA4=${ENC_FA4:-} ${FP8:+FP8=$FP8} ${ENVX:-} bash runs/htr/parse_serve.sh $READER 2>&1 | tee $D/serve.log"
until curl -s -m 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; do
  sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x benchsrv || { echo "FAILED server (see $D/serve.log)"; exit 1; }
  [ $BORROWED = 1 ] && [ -n "$(others)" ] && { tmux kill-window -t htr:=benchsrv 2>/dev/null; echo "another user's process is on GPU $GPU: our server stopped"; exit 3; }
done
REQUEST='{"repetition_penalty": 1.0, "repetition_detection": null, "max_tokens": 4000}'
export REQUEST OMP_NUM_THREADS=1
guarded uv run -q --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:$PORT/v1 $WARM $D/warm.jsonl 1 > /dev/null 2>>$D/client.err
mkdir -p $D/pages; n=0; for f in ${SRC:-$PWD/runs/htr/test_read_old_pipeline/images}/*.jpg; do n=$((n + 1)); [ $n -gt ${PAGES:-3} ] && break; ln -sf "$f" $D/pages/; done
curl -s -X POST http://127.0.0.1:$PORT/start_profile -o /dev/null -w "start_profile %{http_code}\n"
guarded uv run -q --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:$PORT/v1 $D/pages $D/reads.jsonl ${CONC:-1} 2>>$D/client.err > $D/line.txt; tail -n 1 $D/line.txt
curl -s -m 900 -X POST http://127.0.0.1:$PORT/stop_profile -o /dev/null -w "stop_profile %{http_code}\n"
sleep 3; tmux kill-window -t htr:=benchsrv 2>/dev/null
ls -la $D | grep -v "pages\|warm" | awk '{print $5, $9}'
