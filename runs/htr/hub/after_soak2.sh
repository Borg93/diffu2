#!/bin/bash
# CURATION E99 (11 Dec): the draft under production load, behind after_soak.sh on GPU 0. vLLM's docs
# (features/speculative_decoding: adaptive_verification.md, dynamic_speculative_decoding.md) say a fixed draft length
# is wrong at high load: every rejected draft token costs verification compute. The 100,000-page read accepted 51 %
# of its drafted tokens (8.2 of 16 a draft) at 128 in flight. Three arms, 2,000 pool pages (soak_pages_2000), 128 in
# flight, a fresh server each, three rounds in turn, the server as parse_serve.sh starts it by default:
#   base   draft 16 (as now)
#   adapt  draft 16 with "enable_adaptive_verification": true (budget from a cost model profiled at start-up)
#   k8     draft 8
#   k32    draft 32, and adapt32: draft 32 with adaptive verification. Added 11 Dec 20:10 on reading vLLM's
#          speculative-decoding pages again: "Set num_speculative_tokens to the checkpoint's block size minus one"
#          (README, DSpine; lilicorr.md says the same and that other lengths "may degrade acceptance length
#          unpredictably"). Our draft's config has block_size 33, so the trained length is 32; we serve 16, and 32
#          was never measured cleanly (register, E50's row).
# Then base and adapt once on the 200 test pages at 64 in flight for the CER (the draft must not change the reading).
#   bash runs/htr/hub/after_soak2.sh      Results: /mnt/scratch/gabriel/htr/after_soak2/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak2; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
READER=$S/hub_stage_1211/reader_fastproc
ADAPT="--speculative-config {\"method\":\"dflash\",\"model\":\"$READER/dflash2\",\"num_speculative_tokens\":16,\"enable_adaptive_verification\":true}"
ADAPT32="--speculative-config {\"method\":\"dflash\",\"model\":\"$READER/dflash2\",\"num_speculative_tokens\":32,\"enable_adaptive_verification\":true}"
# (11 Dec 20:05: started in a tmux window in a fixed order, no longer waiting on the queue before)
# 11 Dec 20:25, before it started: (1) on vLLM main with the registered attention class, as after_soak3-6 (the build
# that has FP8 attention); (2) parse_serve.sh's fixed CUDA-graph list covers 64 pages at draft 16 only, so at 128 in
# flight every arm decoded partly without a graph, draft 32 from 33 pages up: all arms now run CG=seqs (graphs sized
# for 128 pages at the arm's draft length), and old64 is base with the fixed list, to measure the list itself.
run() {  # run NAME CONCS DRAFT PAGES EXTRA [ENVX]
  name=$1
  env GPU=0 RULES=norepeat DRAFTS=$3 CONCS="$2" PAGES=$4 EXTRA="$5" COMPILE_ENC=1 ENC_FA4=4 VENV=$M FA4_CODE= ENVX="${6-CG=seqs}" READER=$READER OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  echo "$name: exit $code faults $(cat $O/$name/serve_*.log 2>/dev/null | grep -c illegal) $(grep -o '"pages_per_s": [0-9.]*\|"tokens_per_s": [0-9.]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ') | spec $(cat $O/$name/spec_*.txt 2>/dev/null | grep -o '[a-z_]*_total{[^}]*} [0-9.e+]*' | sed 's/{[^}]*}//; s/vllm:spec_decode_num_//' | tr '\n' ' ') | $(grep -v '^\s*$' $O/$name/cer.txt 2>/dev/null | tail -n 1 | cut -c1-60)" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3  # the card was given back
}
POOL=$S/soak_pages_2000; TEST=runs/htr/test_read_old_pipeline/images
for r in 1 2 3; do
  run old64_$r 128 16 $POOL "" ""
  run base_$r 128 16 $POOL ""
  run adapt_$r 128 16 $POOL "$ADAPT"
  run k8_$r 128 8 $POOL ""
  run k32_$r 128 32 $POOL ""
  run adapt32_$r 128 32 $POOL "$ADAPT32"
done
run base_test 64 16 $TEST ""
run adapt_test 64 16 $TEST "$ADAPT"
run k32_test 64 32 $TEST ""
run adapt32_test 64 32 $TEST "$ADAPT32"
echo "after_soak2 finished $(date '+%F %T')" | tee -a $O/summary.txt
