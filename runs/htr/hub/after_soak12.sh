#!/bin/bash
# CURATION E99 (11 Dec): after_soak11.sh: FP8 weights on the encoder's MLP layers only (54), with FP8 attention, read
# the dev set's running text as the base does (better / worse pages level) where all 108 layers lean worse; per-channel
# scales are no better than per-tensor. Here, on GPU 0:
#   1 where the GPU time goes once the encoder is in FP8: torch profiles under load (48 pages, 16 in flight, draft
#     16) of attention + MLP ("am") and attention + all linears ("all"), beside after_soak7's fa4_load / fp8_load;
#   2 the production shape: 2,000 pool pages at 128 in flight, two rounds in turn: base, am, all;
#   3 the attention projections alone (qkv, proj: the other 54) with FP8 attention on the dev set, two rounds: which
#     half of the linears moves the reads.
#   bash runs/htr/hub/after_soak12.sh      Results: /mnt/scratch/gabriel/htr/after_soak12/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak12; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
READER=$S/hub_stage_1211/reader_fastproc; DEV=$S/rlvr/data_dev_all/images; POOL=$S/soak_pages_2000
ATTN8="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $S/after_soak3/fp8_scales_pool.json"
lin() { echo "--quantization-config {\"targets\":{\"$1\":\"fp8_per_tensor\"}}"; }
AM="$(lin '*model_encoder.encoder.layer.*.mlp.fc?') $ATTN8"; ALL="$(lin '*model_encoder.encoder.layer.*') $ATTN8"
AP="$(lin '*model_encoder.encoder.layer.*.attention.*') $ATTN8"
prof() {  # prof NAME EXTRA
  GPU=0 NAME=$1 DRAFT=16 PAGES=48 CONC=16 OUT=$O VENV=$M COMPILE_ENC=1 ENC_FA4=4 XEXTRA="$2" READER=$READER bash runs/htr/hub/profile_serve.sh > $O/$1.run.log 2>&1
  code=$?; echo "$1: exit $code $(tail -n 1 $O/prof_$1/line.txt 2>/dev/null | cut -c1-160)" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3
}
run() {  # run NAME PAGES CONC EXTRA
  name=$1
  env GPU=0 RULES=norepeat DRAFTS=16 CONCS=$3 PAGES=$2 COMPILE_ENC=1 VENV=$M ENC_FA4=4 FA4_CODE="" EXTRA="$4" READER=$READER OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  log=$(ls $O/$name/serve_*.log 2>/dev/null | head -n 1)
  kernels=$(grep -h -A6 'Backends selected for RadioMBart' "$log" 2>/dev/null | grep -E 'linear +\||attention +\|' | awk -F'|' '{gsub(/ +/," ",$2); gsub(/^ +| +$/,"",$3); printf "%s x%s; ", $3, $2}')
  echo "$name: exit $code faults $(grep -c illegal "$log" 2>/dev/null) kernels '$kernels' $(grep -o '"pages_per_s": [0-9.]*\|"not_stopped": [0-9]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ')" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3
}
prof am_load "$AM"; prof all_load "$ALL"
for r in 1 2; do run base_pool_$r $POOL 128 ""; run am_pool_$r $POOL 128 "$AM"; run all_pool_$r $POOL 128 "$ALL"; done
for r in 1 2; do run ap_dev_$r $DEV 64 "$AP"; done
B=$S/after_soak11; f=reads_norepeat_draft16_c64.jsonl
args="base_1=$B/base_1/$f base_2=$B/base_2/$f"; for n in ap_dev_1 ap_dev_2; do [ -s $O/$n/$f ] && args="$args $n=$O/$n/$f"; done
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz --with numpy python runs/htr/hub/pair_dev.py $args 2>&1 | grep "base_. -> ap\|^==" | cut -c1-330 | tee -a $O/summary.txt
echo "after_soak12 finished $(date '+%F %T')" | tee -a $O/summary.txt
