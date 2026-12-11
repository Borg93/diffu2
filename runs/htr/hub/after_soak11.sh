#!/bin/bash
# CURATION E99 (11 Dec): which FP8 scale layout for the encoder's linear layers keeps the reading. after_soak10.sh:
# per-tensor scales with FP8 attention give +30 % and a CER on running text inside the noise, but more pages read
# worse than better (about 260 against 218 of 954) and one table page breaks in every run (fdd38a895866_right, 22
# edits to about 355). vLLM's online schemes with finer scales (features/quantization/online.md): fp8_per_block
# (weights per 128x128 block, activations per 1x128 block) and fp8_per_channel (weights per output channel,
# activations per token). All with FP8 attention, the 974 dev pages, 64 in flight, a fresh server each, two rounds
# in turn: base, tensor, block, channel, mlp (per-tensor on the MLP's 54 layers only). An arm vLLM refuses is
# dropped after its first try. Then dev_without_tables.py and pair_dev.py.
#   bash runs/htr/hub/after_soak11.sh      Results: /mnt/scratch/gabriel/htr/after_soak11/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak11; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
DEV=$S/rlvr/data_dev_all/images
ATTN8="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $S/after_soak3/fp8_scales_pool.json"
lin() { echo "--quantization-config {\"targets\":{\"$1\":\"$2\"}}"; }
run() {  # run NAME EXTRA
  name=$1
  env GPU=${GPU:-0} RULES=norepeat DRAFTS=16 CONCS=64 PAGES=$DEV COMPILE_ENC=1 VENV=$M ENC_FA4=4 FA4_CODE="" EXTRA="$2" READER=$S/hub_stage_1211/reader_fastproc OUT=$O/$name bash runs/htr/hub/speed_norepeat.sh > $O/$name.run.log 2>&1
  code=$?
  log=$(ls $O/$name/serve_*.log 2>/dev/null | head -n 1)
  kernels=$(grep -h -A6 'Backends selected for RadioMBart' "$log" 2>/dev/null | grep -E 'linear +\||attention +\|' | awk -F'|' '{gsub(/ +/," ",$2); gsub(/^ +| +$/,"",$3); printf "%s x%s; ", $3, $2}')
  err=""; [ $code != 0 ] && err=" | error: $(grep -h 'ValueError\|NotImplementedError\|Error:' "$log" 2>/dev/null | grep -v 'Engine core init' | tail -n 1 | cut -c1-260)"
  echo "$name: exit $code faults $(grep -c illegal "$log" 2>/dev/null) kernels '$kernels' $(grep -o '"pages_per_s": [0-9.]*\|"not_stopped": [0-9]*' $O/$name/results.jsonl 2>/dev/null | tr '\n' ' ')$err" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3  # the card was given back
  return $code
}
ALL='*model_encoder.encoder.layer.*'; skip=" "
for r in 1 2; do
  run base_$r ""
  for arm in tensor block channel mlp; do
    case "$skip" in *" $arm "*) continue;; esac
    case $arm in tensor) x=$(lin "$ALL" fp8_per_tensor);; block) x=$(lin "$ALL" fp8_per_block);; channel) x=$(lin "$ALL" fp8_per_channel);; mlp) x=$(lin '*model_encoder.encoder.layer.*.mlp.fc?' fp8_per_tensor);; esac
    run ${arm}_$r "$x $ATTN8" || skip="$skip$arm "
  done
done
args=""; for n in base_1 base_2 tensor_1 tensor_2 block_1 block_2 channel_1 channel_2 mlp_1 mlp_2; do f=$O/$n/reads_norepeat_draft16_c64.jsonl; [ -s $f ] && args="$args $n=$f"; done
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/rlvr/dev_without_tables.py $args 2>&1 | tee -a $O/summary.txt
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz --with numpy python runs/htr/hub/pair_dev.py $args 2>&1 | cut -c1-330 | tee -a $O/summary.txt
echo "after_soak11 finished $(date '+%F %T')" | tee -a $O/summary.txt
