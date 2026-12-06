#!/bin/bash
# covered per page (CURATION E86): the writing layer once more over the pools' low-covered openings of handwritten
# running text (50,966 scans: covered < 0.8, cut in two, fold found), each page's numbers beside the scan's.
# Waits for the soak run to end, then runs on GPU 2 beside the re-read of the re-cut test pages (about 40 minutes,
# not timed), and is cut after 25 minutes so GPU 2 is empty when rl_full.sh asks for it (it waits 20 minutes).
# Resumable: the parts in $D/parts are skipped on a second start.
#   tmux new -d -s covered "bash runs/htr/covered_pages.sh"      Log: runs/htr/covered_pages.log
cd /home/gabriel/Desktop/diffu2 || exit 1
LOG=runs/htr/covered_pages.log
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
D=/mnt/scratch/gabriel/htr/covered_pages_1206
W="pool != 'gt' AND kind = 'handwritten_text' AND is_table = false AND lines > 5 AND covered < 0.8"
ended() { grep -c "finished (the soak run)" runs/htr/sglang_soak.log; }
before=$(ended)
log "waiting for the soak run to end ($before ends in its log so far)"
while [ "$(ended)" -le "$before" ]; do sleep 30; done
sleep 60
if pgrep -f "bash runs/htr/rl_full.sh" > /dev/null; then log "the RL run has started already: not started"; exit 0; fi
log "started on GPU 2 (25 minutes at most); $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
CUDA_VISIBLE_DEVICES=2 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 timeout -k 30 25m uv run diffu-curate writing --out $D/parts \
  --where "$W" --pages $D/folds.lance --workers 20 >> $LOG 2>&1
log "ended with $?; parts: $(ls $D/parts 2>/dev/null | wc -l); GPU 2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)"
