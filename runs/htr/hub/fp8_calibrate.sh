#!/bin/bash
# FP8 scales for a reader checkpoint's encoder attention (CURATION E99; docs/SERVING.md). FP8 attention under
# torch.compile needs static scales, one q/k/v triple per encoder layer. Here a server of the checkpoint runs FP8
# attention with dynamic scales (encoder not compiled), reads pages of the kind it will serve, and vLLM saves the
# scales it settled on (--mm-encoder-fp8-scale-save-path, at every wrap of its 16-call history, margin 1.5).
# parse_serve.sh switches FP8 on by itself for a model folder that holds fp8_encoder_scales.json.
#   GPU=0 bash runs/htr/hub/fp8_calibrate.sh MODEL_DIR [PAGES_DIR] [OUT.json]
# parse_serve.sh runs it by itself for a checkpoint that has no scales yet (12 Dec). DRAFT (16; 0 for a folder
# without a draft) and FRACTION are the launcher's. It is not a measurement: it does not wait for a quiet card, and
# its server has a port and a window of its own.
# PAGES_DIR: 2,000 pool pages by default. OUT: MODEL_DIR/fp8_encoder_scales.json by default. About 5 minutes.
cd /home/gabriel/Desktop/diffu2 || exit 1
MODEL=${1:?the model folder}; PAGES=${2:-}; PAGES=${PAGES:-/mnt/scratch/gabriel/htr/soak_pages_2000}; OUT=${3:-$MODEL/fp8_encoder_scales.json}
W=/mnt/scratch/gabriel/htr/fp8_calibrate/$(basename $MODEL)_$(date +%m%d_%H%M); mkdir -p $W
timeout 1500 env GPU=${GPU:-2} QUIET=0 PORT=8019 WIN=calsrv RULES=norepeat DRAFTS=${DRAFT:-16} CONCS=128 PAGES=$PAGES READER=$MODEL COMPILE_ENC=0 OUT=$W \
  EXTRA="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-save-path $W/scales.json --mm-encoder-fp8-scale-save-every-wrap" \
  bash runs/htr/hub/speed_norepeat.sh > $W/run.log 2>&1; code=$?
tmux kill-window -t htr:=calsrv 2>/dev/null  # also after a timeout (25 minutes)
[ $code = 0 ] || { echo "the calibration read failed (exit $code): $W/run.log"; exit 1; }
[ -s $W/scales.json ] || { echo "no scale file was written: $W"; exit 1; }
cp $W/scales.json $OUT.new && mv $OUT.new $OUT
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d), 'layers,', 'q scale', min(v['q'] for v in d.values()), 'to', max(v['q'] for v in d.values()), '->', sys.argv[1])" $OUT
