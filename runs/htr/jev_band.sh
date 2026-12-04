#!/bin/bash
# 4 Dec: Jev over the band where it helps (CURATION E82; Gabriel 4 Dec: "if you well analysed the Jev stuff I trust
# you"). E79 on the calibration scans: under a reader disagreement of 0.10 Jev has nothing to find (1 to 3 % bad),
# from 0.10 to 0.40 it lifts the AUC inside the band from 0.77-0.79 to 0.81-0.83. So: every pool scan from 0.10 to
# 0.40 that has no Jev score, each labelled line scored (diffu_htr_train.jev.score, about 160 lines a second a card).
#
# The scans are listed once (jev_band_pairs.py, after the pool read and its columns: it waits for both), shuffled, in
# two halves a and b, each also back to front (.rev), so two cards meet in the middle of a half:
#   GPU=2 ORDER="b a.rev" bash runs/htr/jev_band.sh     in GPU 2's queue (before_filler.sh), after the full-size RL run
#   GPU=1 ORDER="a b.rev" bash runs/htr/jev_band.sh     on GPU 1 while its owner's job is away
# The scorer is called for CHUNK scans at a time (a call skips the scans the folder holds when it starts, so the two
# cards do not score each other's), until a list has none left; a stop loses at most the 5,000 scans of an unwritten
# part, and a later start goes on. Scores: runs/htr/curate/jev/scores (where the trial's 20,000 are), joined as
# columns afterwards by hand, alone on the table (flock runs/htr/curate/scans.lock ... jev_to_lance.py).
# On another card than GPU 2 it looks every 20 seconds for a process of another user there and ends at once when one
# appears (exit 3); vLLM takes 0.3 of the card.
# Log: runs/htr/jev_band.log; the scorer's lines in runs/htr/jev_band.gpu$GPU.log
cd /home/gabriel/Desktop/diffu2 || exit 1
GPU=${GPU:-2}; ORDER=${ORDER:-b a.rev}; CHUNK=${CHUNK:-50000}
LOG=${LOG:-runs/htr/jev_band.log}; SLOG=${LOG%.log}.gpu$GPU.log; FREE=${FREE:-2000}  # LOG, STEM, OUT, PY, FREE, NOWAIT: a dry test's
log() { echo "[$(date '+%F %T')] GPU $GPU: $*" | tee -a $LOG; }
STEM=${STEM:-/mnt/scratch/gabriel/htr/quality/jev_band/band}; OUT=${OUT:-runs/htr/curate/jev/scores}
PY=${PY:-packages/htr_train/envs/vllm/.venv/bin/python}; MODEL=runs/htr/final/hub/diffu-minicpm-ocr-htr-jev
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
others() {  # processes on the card that are not ours
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "^$uuid" | cut -d, -f2); do
    owner=$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')  # empty: a process of ours that ended since the listing
    [ -z "$owner" ] || [ "$owner" = "$(id -u)" ] || echo "$pid"
  done
}
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU; }
held() { cat $OUT/part-*.jsonl 2>/dev/null | wc -l; }

# the list needs every pool's reading as a column: the pool read's closing line, and no columns refresh running
[ "${NOWAIT:-0}" = 1 ] || until grep -q "pool_v5 read:" runs/htr/pool_rest_read.log 2>/dev/null && ! tmux has-session -t =columns 2>/dev/null; do sleep 120; done
mkdir -p "$(dirname $STEM)"
(
  flock 9
  if [ ! -s $STEM.a.tsv ]; then
    log "listing the band's scans (about 10 minutes)"
    NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 nice -n 10 uv run python runs/htr/curate/prototypes/jev_band_pairs.py $STEM.new >> $LOG 2>&1 \
      && tac $STEM.new.a.tsv > $STEM.a.rev.tsv && tac $STEM.new.b.tsv > $STEM.b.rev.tsv && mv $STEM.new.b.tsv $STEM.b.tsv && mv $STEM.new.a.tsv $STEM.a.tsv
  fi
) 9> $STEM.lock
[ -s $STEM.a.tsv ] || { log "no list of scans ($STEM.a.tsv): not started"; exit 1; }

for _ in $(seq 120); do [ "$(used)" -lt $FREE ] && [ -z "$(others)" ] && break; [ "$GPU" = 2 ] || break; sleep 10; done
[ "$(used)" -lt $FREE ] && [ -z "$(others)" ] || { log "the card is in use ($(used) MiB): not started"; exit 2; }
log "Jev over the band: lists $ORDER, $(wc -l < $STEM.a.tsv) and $(wc -l < $STEM.b.tsv) scans in the halves; $(held) scans scored before"

for list in $ORDER; do
  while :; do
    before=$(held)
    setsid bash -c "CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m diffu_htr_train.jev.score $STEM.$list.tsv $OUT --model $MODEL --limit $CHUNK >> $SLOG 2>&1" & job=$!
    while kill -0 $job 2>/dev/null; do
      if [ "$GPU" != 2 ] && [ -n "$(others)" ]; then
        log "another user's process is on the card: stopping ($(held) scans scored)"
        kill -TERM -- "-$job" 2>/dev/null; sleep 20; kill -KILL -- "-$job" 2>/dev/null; sleep 5
        log "stopped; the card $(used) MiB"; exit 3
      fi
      sleep 20
    done
    wait $job; status=$?
    now=$(held); todo=$(grep -a -o "[0-9]* to score" $SLOG | tail -n 1 | cut -d' ' -f1)
    log "$list: a call ended with $status: ${todo:-?} were to score, $(( now - before )) more scans held ($now in all); $(grep -a ' a second' $SLOG | tail -n 1 | grep -o '[0-9.]* scans and [0-9]* lines a second')"
    [ $status = 0 ] || { log "$list: the scorer FAILED: $(tail -n 3 $SLOG | cut -c1-300 | tr '\n' ';')"; exit 1; }
    # none left, or only scans that cannot be read (they are never written, so they come back each call)
    { [ "${todo:-0}" = 0 ] || [ "$now" = "$before" ]; } && break
  done
  log "$list: done"
done
log "finished (Jev over the band): $(held) scans scored; join them alone on the table: flock runs/htr/curate/scans.lock uv run python runs/htr/curate/prototypes/jev_to_lance.py"
