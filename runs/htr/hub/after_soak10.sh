#!/bin/bash
# CURATION E99 (11 Dec): the encoder all in FP8. after_soak3.sh: FP8 attention (cuDNN, static scales) +13 %;
# after_soak4.sh: FP8 weights for the encoder's 108 linear layers (online, per tensor, Cutlass kernel) +12.6 %, each
# with the CER unchanged on the 200 test pages. Here the two together beside each alone and the base, vLLM main,
# registered attention class, compiled encoder, draft 16, a fresh server each, in turn. PART picks the pages:
#   test  200 test pages, 64 in flight, two rounds: base, attn, lin, both (after_soak4.sh has three more of base and lin)
#   dev   974 dev pages, 64 in flight, two rounds: base, lin, both (attn alone is after_soak5.sh's); then
#         dev_without_tables.py: all 974, the 954 without tables, the 20 table pages
#   pool  2,000 pool pages, 128 in flight, two rounds: base, both
#   PART="test dev" bash runs/htr/hub/after_soak10.sh     Results: /mnt/scratch/gabriel/htr/after_soak10/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak10; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
TEST=runs/htr/test_read_old_pipeline/images; DEV=$S/rlvr/data_dev_all/images; POOL=$S/soak_pages_2000
ATTN8="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $S/after_soak3/fp8_scales_pool.json"
LIN8='--quantization-config {"targets":{"*model_encoder.encoder.layer.*":"fp8_per_tensor"}}'
run() {  # run NAME PAGES CONC EXTRA
  name=$1
  env GPU=${GPU:-0} RULES=norepeat DRAFTS=16 CONCS=$3 PAGES=$2 COMPILE_ENC=1 VENV=$M ENC_FA4=4 FA4_CODE="" EXTRA="$4" READER=$S/hub_stage_1211/reader_fastproc OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  log=$(ls $O/$name/serve_*.log 2>/dev/null | head -n 1)
  kernels=$(grep -h -A6 'Backends selected for RadioMBart' "$log" 2>/dev/null | grep -E 'linear +\||attention +\|' | awk -F'|' '{gsub(/ +/," ",$2); gsub(/^ +| +$/,"",$3); printf "%s x%s; ", $3, $2}')
  err=""; [ $code != 0 ] && err=" | error: $(grep -h 'Error' "$log" 2>/dev/null | tail -n 1 | cut -c1-220)"
  echo "$name: exit $code faults $(grep -c illegal "$log" 2>/dev/null) kernels '$kernels' $(grep -o '"pages_per_s": [0-9.]*\|"not_stopped": [0-9]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ') | $(grep -v '^\s*$' $O/$name/cer.txt 2>/dev/null | tail -n 1 | cut -c1-140)$err" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3  # the card was given back
  return $code
}
for part in ${PART:-test dev}; do
  case $part in
    test) for r in 1 2; do run base_$r $TEST 64 ""; run attn_$r $TEST 64 "$ATTN8"; run lin_$r $TEST 64 "$LIN8"; run both_$r $TEST 64 "$LIN8 $ATTN8"; done;;
    dev)
      for r in 1 2; do run base_dev_$r $DEV 64 ""; run lin_dev_$r $DEV 64 "$LIN8"; run both_dev_$r $DEV 64 "$LIN8 $ATTN8"; done
      args=""; for n in base_dev_1 lin_dev_1 both_dev_1 base_dev_2 lin_dev_2 both_dev_2; do f=$O/$n/reads_norepeat_draft16_c64.jsonl; [ -s $f ] && args="$args $n=$f"; done
      RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/rlvr/dev_without_tables.py $args 2>&1 | tee -a $O/summary.txt
      # page by page beside the run-to-run noise (the two base runs come first: that pair is the noise)
      args=""; for n in base_dev_1 base_dev_2 lin_dev_1 lin_dev_2 both_dev_1 both_dev_2; do f=$O/$n/reads_norepeat_draft16_c64.jsonl; [ -s $f ] && args="$args $n=$f"; done
      RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz --with numpy python runs/htr/hub/pair_dev.py $args 2>&1 | cut -c1-330 | tee -a $O/summary.txt;;
    pool) for r in 1 2; do run base_pool_$r $POOL 128 ""; run both_pool_$r $POOL 128 "$LIN8 $ATTN8"; done;;
  esac
done
echo "after_soak10 ($PART) finished $(date '+%F %T')" | tee -a $O/summary.txt
