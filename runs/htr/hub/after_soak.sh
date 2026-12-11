#!/bin/bash
# CURATION E99 (11 Dec): GPU 0's tests behind the 100,000-page read (prod_soak.sh), each on the 200 test pages with a
# fresh server (speed_norepeat.sh: waits for a quiet card, stops when another user's process appears).
#  1 guard: the FlashAttention 4 code of 29 Oct with only `if work_tile.is_valid_tile:` added to the SM80/SM120 kernel
#    (fa4_kernel_code_guard_only), packed pages, 64 in flight, three runs. The code without it faulted 4 of 5.
#  2 oot against patch: ENC_FA4=3 (registered subclass, encoder_fa4_oot.py) and ENC_FA4=1, compiled encoder, newer
#    kernel code, 64 in flight, three runs each in turn; then ENC_FA4=3 at 1 and 8 in flight.
#   bash runs/htr/hub/after_soak.sh      Results: /mnt/scratch/gabriel/htr/after_soak/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak; mkdir -p $O; NEWCODE=$S/fa4_kernel_code_81444e56e
until grep -q "finished:\|FAILED\|stopped at" $S/prod_soak/soak.log; do sleep 60; done
run() {  # run NAME CONCS then the environment of the server
  name=$1; concs=$2; shift 2
  env GPU=0 RULES=norepeat DRAFTS=16 CONCS="$concs" READER=$S/hub_stage_1211/reader_fastproc OUT=$O/$name "$@" bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  echo "$name: exit $code faults $(cat $O/$name/serve_*.log 2>/dev/null | grep -c illegal) fa4 $(cat $O/$name/serve_*.log 2>/dev/null | grep -c 'encoder attention runs FlashAttention 4') $(grep -o '"conc[a-z_]*": [0-9]*\|"pages_per_s": [0-9.]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ') | $(grep -v '^\s*$' $O/$name/cer.txt 2>/dev/null | tail -n 1)" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3  # the card was given back
}
for r in 1 2 3; do run guard_$r 64 COMPILE_ENC=0 ENC_FA4=1 FA4_CODE=$S/fa4_kernel_code_guard_only; done
for r in 1 2 3; do
  run oot_$r 64 COMPILE_ENC=1 ENC_FA4=3 FA4_CODE=$NEWCODE
  run patch_$r 64 COMPILE_ENC=1 ENC_FA4=1 FA4_CODE=$NEWCODE
done
run oot_low "1 8" COMPILE_ENC=1 ENC_FA4=3 FA4_CODE=$NEWCODE
echo "after_soak finished $(date '+%F %T')" | tee -a $O/summary.txt
