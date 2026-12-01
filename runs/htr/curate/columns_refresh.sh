#!/bin/bash
# 1 Dec: the feature columns that follow the pool read, refreshed on the CPU (CURATION, "Feature columns still to
# fill", F2 and F7; re-runnable, run again as the read goes on): the reader's reading and disagreement of the pages
# read since the last join (train_pages.lance: read_nemotron, read_finish, read_chars, read_disagreement), the loop
# detector's verdict on them (loop_scan.py, then read_looped, max_repeated_ngram), and the same gathered per scan
# (scans.lance: pages_read, read_disagreement, read_looped, turned). Each join tags the table's version first and takes
# the table's lock, so nothing else writes it meanwhile; the state before and after is column_state.py's. Only the
# reads step takes set names: the others join what stands on disk.
#   tmux new -d -s columns "bash runs/htr/curate/columns_refresh.sh [SET ...]"     (default: pool_v3 pool_v4)
# Log: runs/htr/curate/columns_refresh.log
cd /home/gabriel/Desktop/diffu2 || exit 1
exec >> runs/htr/curate/columns_refresh.log 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
export NUMPY_MADVISE_HUGEPAGE=0 ARROW_DEFAULT_MEMORY_POOL=system   # dmlpai01: large arrays stall without them
SETS=${*:-pool_v3 pool_v4}; P=runs/htr/curate/prototypes
log "columns refresh for: $SETS; read so far: $(for s in $SETS; do echo -n "$s $(wc -l < runs/htr/curate/pool_read/${s}_vllm.jsonl) "; done)"
log "state before"; uv run python $P/column_state.py | tail -n 40
log "reads" && flock runs/htr/curate/pages.lock nice -n 10 uv run --with rapidfuzz python $P/page_columns_to_lance.py reads $SETS \
  && log "loop scan" && PYTHONPATH=/mnt/scratch/gabriel/src/Nemotron/src nice -n 10 /mnt/scratch/gabriel/envs/parse_rlvr/venv/bin/python $P/loop_scan.py 16 $SETS \
  && log "loops" && flock runs/htr/curate/pages.lock nice -n 10 uv run --with rapidfuzz python $P/page_columns_to_lance.py loops \
  && log "per scan" && flock runs/htr/curate/scans.lock nice -n 10 uv run --with rapidfuzz python $P/page_checks_to_lance.py \
  && log "every join done" || log "STOPPED: the step above failed; the tables keep the tag written before it"
log "state after"; uv run python $P/column_state.py | tail -n 40
log "finished (columns refresh)"
