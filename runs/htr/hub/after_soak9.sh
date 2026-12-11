#!/bin/bash
# CURATION E99 (11 Dec): adaptive verification with the decoder backend that allows it. after_soak2.sh's adaptive
# arms were refused at start: "Adaptive verification replays decode cudagraphs whose per-request query lengths vary
# up to 17, but FlashAttentionBackend allows none ... use a backend that does" (in vLLM main the FLASHINFER backend
# defines get_varlen_cudagraph_max_query_len). Behind after_soak8.sh on GPU 0, as after_soak2.sh: vLLM main,
# registered attention class, compiled encoder, graphs sized for the load, 2,000 pool pages, 128 in flight, a fresh
# server each, two rounds in turn:
#   base        draft 16, FlashAttention decoder (as now)
#   fi          draft 16, FlashInfer decoder: the backend's own effect
#   fi_adapt    the same with adaptive verification
#   fi_adapt32  draft 32 with adaptive verification
# then fi and fi_adapt once on the 200 test pages at 64 in flight for the CER.
#   bash runs/htr/hub/after_soak9.sh      Results: /mnt/scratch/gabriel/htr/after_soak9/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak9; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
READER=$S/hub_stage_1211/reader_fastproc
ADAPT="--speculative-config {\"method\":\"dflash\",\"model\":\"$READER/dflash2\",\"num_speculative_tokens\":16,\"enable_adaptive_verification\":true}"
ADAPT32="--speculative-config {\"method\":\"dflash\",\"model\":\"$READER/dflash2\",\"num_speculative_tokens\":32,\"enable_adaptive_verification\":true}"
FI="CG=seqs ATTN='{\"backend\":\"FLASHINFER\"}'"
run() {  # run NAME CONCS DRAFT PAGES EXTRA ENVX
  name=$1
  env GPU=${GPU:-0} RULES=norepeat DRAFTS=$3 CONCS="$2" PAGES=$4 EXTRA="$5" COMPILE_ENC=1 ENC_FA4=4 VENV=$M FA4_CODE= ENVX="$6" READER=$READER OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  log=$(ls $O/$name/serve_*.log 2>/dev/null | head -n 1)
  echo "$name: exit $code faults $(grep -c illegal "$log" 2>/dev/null) kernels '$(grep -A6 'Backends selected for RadioMBart' "$log" 2>/dev/null | grep -o 'attention *| *[0-9]* | [A-Z_0-9]*' | tr -s ' ' | tr '\n' ';')' $(grep -o '"pages_per_s": [0-9.]*\|"tokens_per_s": [0-9.]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ') | spec $(cat $O/$name/spec_*.txt 2>/dev/null | grep -o '[a-z_]*_total{[^}]*} [0-9.e+]*' | sed 's/{[^}]*}//; s/spec_decode_num_//' | tr '\n' ' ') | $(grep -v '^\s*$' $O/$name/cer.txt 2>/dev/null | tail -n 1 | cut -c1-110) | $(grep -h 'ValueError\|Error:' "$log" 2>/dev/null | tail -n 1 | cut -c1-200)" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3
}
POOL=$S/soak_pages_2000; TEST=runs/htr/test_read_old_pipeline/images
for r in 1 2; do
  run base_$r 128 16 $POOL "" "CG=seqs"
  run fi_$r 128 16 $POOL "" "$FI"
  run fi_adapt_$r 128 16 $POOL "$ADAPT" "$FI"
  run fi_adapt32_$r 128 32 $POOL "$ADAPT32" "$FI"
done
run fi_test 64 16 $TEST "" "$FI"
run fi_adapt_test 64 16 $TEST "$ADAPT" "$FI"
echo "after_soak9 finished $(date '+%F %T')" | tee -a $O/summary.txt
