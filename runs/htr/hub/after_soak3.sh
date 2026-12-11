#!/bin/bash
# CURATION E99 (11 Dec): FP8 encoder attention on this card, behind after_soak2.sh on GPU 0. cuDNN's FP8 attention
# alone takes 61 ms a page against 78 for FlashAttention 4 (encoder_cudnn.py, quiet card); attention is about half of
# the GPU's time under load. It changes numbers, so the CER decides. All on vLLM main of 11 Dec (envs/vllm_main) with
# the registered attention class (ENC_FA4=4, encoder_attention_oot.py), each row a fresh server (speed_norepeat.sh).
#   0 oot3_*    our vLLM, ENC_FA4=3 again with a compile cache of its own (it ran a stale FlashAttention 2 graph)
#   1 fa4_test  main, FlashAttention 4, compiled encoder: the base, 200 test pages at 64 in flight
#   2 dyn_test  FP8 with dynamic scales (vLLM's default; encoder not compiled: dynamic scaling moves a counter)
#   3 cal       FP8 dynamic on 2,000 pool pages, scales saved at every wrap of the 16-call history (margin 1.5):
#               calibrated on pool pages so that the test pages stay unseen
#   4 fa4_N / fp8_N   base against FP8 with the saved scales, compiled encoder, test pages, three rounds in turn
#   5 fa4_pool_N / fp8_pool_N   the same on 2,000 pool pages at 128 in flight, two rounds
#   bash runs/htr/hub/after_soak3.sh      Results: /mnt/scratch/gabriel/htr/after_soak3/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak3; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
POOL=$S/soak_pages_2000; TEST=runs/htr/test_read_old_pipeline/images; SCALES=$O/fp8_scales_pool.json
FP8="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8"
# (11 Dec 20:05: started in a tmux window in a fixed order, no longer waiting on the queue before)
run() {  # run NAME CONCS PAGES COMPILE VENV MODE FA4_CODE EXTRA
  name=$1
  env GPU=0 RULES=norepeat DRAFTS=16 CONCS="$2" PAGES=$3 COMPILE_ENC=$4 VENV=$5 ENC_FA4=$6 FA4_CODE=$7 EXTRA="$8" READER=$S/hub_stage_1211/reader_fastproc OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  echo "$name: exit $code faults $(cat $O/$name/serve_*.log 2>/dev/null | grep -c illegal) attention '$(cat $O/$name/serve_*.log 2>/dev/null | grep -o 'encoder attention runs [A-Za-z0-9 ()]*' | sort -u | tr '\n' ';')' $(grep -o '"pages_per_s": [0-9.]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ') | $(grep -v '^\s*$' $O/$name/cer.txt 2>/dev/null | tail -n 1 | cut -c1-140)" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3  # the card was given back
}
for r in 1 2; do run oot3_$r 64 $TEST 1 "" 3 $S/fa4_kernel_code_81444e56e ""; done
run fa4_test 64 $TEST 1 $M 4 "" ""
run dyn_test 64 $TEST 0 $M 4 "" "$FP8"
run cal 128 $POOL 0 $M 4 "" "$FP8 --mm-encoder-fp8-scale-save-path $SCALES --mm-encoder-fp8-scale-save-every-wrap"
[ -s $SCALES ] || { echo "no scale file: FP8 static rows skipped" | tee -a $O/summary.txt; exit 1; }
STATIC="$FP8 --mm-encoder-fp8-scale-path $SCALES"
for r in 1 2 3; do
  run fa4_$r 64 $TEST 1 $M 4 "" ""
  run fp8_$r 64 $TEST 1 $M 4 "" "$STATIC"
done
for r in 1 2; do
  run fa4_pool_$r 128 $POOL 1 $M 4 "" ""
  run fp8_pool_$r 128 $POOL 1 $M 4 "" "$STATIC"
done
echo "after_soak3 finished $(date '+%F %T')" | tee -a $O/summary.txt
