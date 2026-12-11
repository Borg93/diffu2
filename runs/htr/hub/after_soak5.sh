#!/bin/bash
# CURATION E99 (11 Dec): FP8 encoder attention on the 974 dev pages, behind after_soak4.sh on GPU 0. The 200 test
# pages cannot decide it alone: they hold no table page, and two runs of the same server already differ on 72 of 198
# reads (batching; CER 5.26 against 5.31 %), while FP8 with dynamic scales differs on 133 (CER 5.29 against 5.28 %).
# The dev set of E72 has 974 pages, 20 of them tables, with has_table; none was used to calibrate the scales (pool
# pages). vLLM main, registered attention class (ENC_FA4=4), compiled encoder, 64 in flight, a fresh server each:
#   fa4_dev_N   FlashAttention 4 (the base)       fp8_dev_N   cuDNN FP8 with the scales saved by after_soak3.sh
# two rounds in turn, then dev_without_tables.py: all 974, the 954 without tables, the 20 table pages.
#   bash runs/htr/hub/after_soak5.sh      Results: /mnt/scratch/gabriel/htr/after_soak5/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak5; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
DEV=$S/rlvr/data_dev_all/images; SCALES=$S/after_soak3/fp8_scales_pool.json
[ -s $SCALES ] || { echo "no scale file: nothing to compare" | tee -a $O/summary.txt; exit 1; }
STATIC="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $SCALES"
run() {  # run NAME EXTRA
  name=$1
  env GPU=${GPU:-0} RULES=norepeat DRAFTS=16 CONCS=64 PAGES=$DEV COMPILE_ENC=1 VENV=$M ENC_FA4=4 FA4_CODE="" EXTRA="$2" READER=$S/hub_stage_1211/reader_fastproc OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  echo "$name: exit $code faults $(cat $O/$name/serve_*.log 2>/dev/null | grep -c illegal) attention '$(cat $O/$name/serve_*.log 2>/dev/null | grep -o 'encoder attention runs [A-Za-z0-9 ()]*' | sort -u | tr '\n' ';')' $(grep -o '"pages_per_s": [0-9.]*\|"not_stopped": [0-9]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ')" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3  # the card was given back
}
for r in 1 2; do run fa4_dev_$r ""; run fp8_dev_$r "$STATIC"; done
args=""; for n in fa4_dev_1 fp8_dev_1 fa4_dev_2 fp8_dev_2; do f=$O/$n/reads_norepeat_draft16_c64.jsonl; [ -s $f ] && args="$args $n=$f"; done
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/rlvr/dev_without_tables.py $args 2>&1 | tee -a $O/summary.txt
echo "after_soak5 finished $(date '+%F %T')" | tee -a $O/summary.txt
