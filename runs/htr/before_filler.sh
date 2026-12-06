#!/bin/bash
# 4 Dec: what GPU 2 does after the queue's fine-tunes and before its filler (pool_v2_reread.sh calls this first),
# both said by Gabriel on 4 Dec, one after the other:
#   1. the full-size RL run (rl_full.sh, CURATION E81): about 21 hours
#   2. Jev over the scans where the reader and the old label disagree by 0.10 to 0.40 (jev_band.sh, E82): 3 days on
#      one card, less with GPU 1's help
# Each is skipped or goes on where it was when it ran before (their own markers and parts).
# 5 Dec: before them the generator's soak run on GPU 2 and GPU 1 together (sglang_soak.sh, E84; Gabriel 5 Dec: "why
# not do the soak test on both gpus"): about 4.5 hours; it stops Jev on GPU 1 for that long and starts it again.
cd /home/gabriel/Desktop/diffu2 || exit 1
bash runs/htr/sglang_soak.sh
# 6 Dec: the test pages re-cut at the fold, read once more by the five readers (CURATION E85): about an hour, if
# its script is there by then
[ -f runs/htr/test_recut_read.sh ] && bash runs/htr/test_recut_read.sh
bash runs/htr/rl_full.sh
GPU=2 ORDER="b a.rev" bash runs/htr/jev_band.sh
