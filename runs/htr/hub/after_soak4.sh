#!/bin/bash
# CURATION E99 (11 Dec): the next levers from vLLM's own docs, behind after_soak3.sh and after_soak2.sh on GPU 0.
# All on vLLM main of 11 Dec (envs/vllm_main), registered attention class (ENC_FA4=4), compiled encoder, the 200 test
# pages at 64 in flight, a fresh server each (speed_norepeat.sh), CER of every read.
#   1 sync_fa4 / sync_fp8   VLLM_GPU_SYNC_CHECK=warn (usage/troubleshooting.md): vLLM reports every GPU-to-CPU
#       synchronization inside execute_model and sample_tokens after warm-up. Our plug-in and our logits processor
#       must add none. Counted from the server log; the speed of these two rows is not a measurement.
#   2 three rounds in turn of
#       base   as served on main
#       qmlp   the encoder's MLP weights (27 x fc1, fc2) in FP8 at load, one scale a tensor, FP8 activations
#              (features/quantization/online.md: --quantization-config targets; b12x has the FP8 linear kernels for
#              this card family, features/quantization/b12x.md)
#       qenc   all the encoder's linear layers (MLP, qkv, proj) the same way
#       qmx    the encoder's MLP weights as MXFP8 (blocks of 32 with a scale each)
#       b12x   the decoder's attention on the b12x backend (design/attention_backends.md; FLASH_ATTN is the base)
#     An arm whose server does not start in round 1 is left out of rounds 2 and 3; its error line is in the summary.
# The selected kernels are read from the table vLLM logs at start ("Backends selected for ...").
#   bash runs/htr/hub/after_soak4.sh      Results: /mnt/scratch/gabriel/htr/after_soak4/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak4; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
TEST=runs/htr/test_read_old_pipeline/images; SCALES=$S/after_soak3/fp8_scales_pool.json
run() {  # run NAME EXTRA ENVX
  name=$1
  env GPU=${GPU:-0} RULES=norepeat DRAFTS=16 CONCS=64 PAGES=$TEST COMPILE_ENC=1 VENV=$M ENC_FA4=4 FA4_CODE="" EXTRA="$2" ENVX="$3" READER=$S/hub_stage_1211/reader_fastproc OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  log=$(ls $O/$name/serve_*.log 2>/dev/null | head -n 1)
  kernels=$(grep -h -A6 'Backends selected for RadioMBart' "$log" 2>/dev/null | grep -E 'linear +\||attention +\|' | awk -F'|' '{gsub(/ +/," ",$2); gsub(/^ +| +$/,"",$3); printf "%s x%s; ", $3, $2}')
  sync=$(grep -c 'synchronizing CUDA operation\|Implicit GPU<->CPU sync' "$log" 2>/dev/null)
  err=""; [ $code != 0 ] && err=" | error: $(grep -h 'Error' "$log" 2>/dev/null | tail -n 1 | cut -c1-220)"
  echo "$name: exit $code faults $(grep -c illegal "$log" 2>/dev/null) sync-warnings $sync kernels '$kernels' $(grep -o '"pages_per_s": [0-9.]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ') | $(grep -v '^\s*$' $O/$name/cer.txt 2>/dev/null | tail -n 1 | cut -c1-140)$err" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3  # the card was given back
  return $code
}
run sync_fa4 "" "VLLM_GPU_SYNC_CHECK=warn"
[ -s $SCALES ] && run sync_fp8 "--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $SCALES" "VLLM_GPU_SYNC_CHECK=warn"
# 20:55: the first patterns (encoder.*...) matched no layer: vLLM names a layer by its constructor prefix, which
# starts with a dot here (.encoder.model_encoder...), and its own examples start with *. Checked against
# is_equal_or_regex_match on the CPU. The summary's kernels column shows whether layers were quantized.
QMLP='--quantization-config {"targets":{"*model_encoder.encoder.layer.*.mlp.fc?":"fp8_per_tensor"}}'
QENC='--quantization-config {"targets":{"*model_encoder.encoder.layer.*":"fp8_per_tensor"}}'
QMX='--quantization-config {"targets":{"*model_encoder.encoder.layer.*.mlp.fc?":"mxfp8"}}'
B12X="ATTN='{\"backend\":\"B12X\"}'"
skip=" "
for r in 1 2 3; do
  run base_$r "" ""
  for arm in qmlp qenc qmx b12x; do
    case "$skip" in *" $arm "*) continue;; esac
    case $arm in qmlp) x=$QMLP; e="";; qenc) x=$QENC; e="";; qmx) x=$QMX; e="";; b12x) x=""; e=$B12X;; esac
    run ${arm}_$r "$x" "$e" || skip="$skip$arm "
  done
done
echo "after_soak4 finished $(date '+%F %T')" | tee -a $O/summary.txt
