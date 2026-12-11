#!/bin/bash
# CURATION E99 (11 Dec): where the card's time goes once the encoder's attention is FP8, behind after_soak6.sh on
# GPU 0. profile_serve.sh (vLLM's torch profiler, 3 test pages one at a time, no draft) on vLLM main with the
# registered attention class and the compiled encoder, FlashAttention 4 and then cuDNN FP8 with after_soak3.sh's
# scales. The 12:45 trace (old build, FlashAttention 2) had the encoder at 101 to 109 ms a page: attention 62 ms,
# bf16 matrix products 32 ms.
#   bash runs/htr/hub/after_soak7.sh      Results: /mnt/scratch/gabriel/htr/after_soak7/prof_{fa4,fp8}/
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak7; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
FP8="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $S/after_soak3/fp8_scales_pool.json"
prof() {  # prof NAME XEXTRA [DRAFT PAGES CONC]
  GPU=0 NAME=$1 DRAFT=${3:-0} PAGES=${4:-3} CONC=${5:-1} OUT=$O VENV=$M COMPILE_ENC=1 ENC_FA4=4 XEXTRA="$2" READER=$S/hub_stage_1211/reader_fastproc bash runs/htr/hub/profile_serve.sh > $O/$1.run.log 2>&1
  code=$?; echo "$1: exit $code $(tail -n 1 $O/prof_$1/line.txt 2>/dev/null | cut -c1-160)" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3
}
prof fa4 ""
prof fp8 "$FP8"
# the same two with the draft and 16 pages in flight (48 pages): the card's time by kernel in a mix nearer production,
# where decode steps carry many pages (the single-page trace cannot show the decoder's share under load)
prof fa4_load "" 16 48 16
prof fp8_load "$FP8" 16 48 16
echo "after_soak7 finished $(date '+%F %T')" | tee -a $O/summary.txt
