#!/bin/bash
# The HTR reader (a Nemotron 3.5 Parse checkpoint) served by vLLM with every setting that was measured to help
# (CURATION E50, E98, E99; the guide is docs/SERVING.md):
#   GPU=1|2 PORT=8011 FRACTION=0.45 SEQS=64 DRAFT=16 (0: no draft) bash runs/htr/parse_serve.sh [MODEL_DIR]
# What it starts by default since 12 Dec (Gabriel: "if something improves why should it not be default"):
#   vLLM main of 11 Dec 2026 (/mnt/scratch/gabriel/envs/vllm_main, built by runs/htr/hub/vllm_main_env.sh), the
#   encoder's layers through torch.compile, our registered attention class for the encoder, and, when the model folder
#   holds FP8 scales for its encoder (fp8_encoder_scales.json), FP8 attention and FP8 weights for the encoder's MLP
#   layers: 11.35 pages a second on pool pages at 128 in flight against 9.35 without FP8, running text read as before.
cd /home/gabriel/Desktop/diffu2 || exit 1
# BORROWED=1 allows GPU 0 or 1 for a time Gabriel has said they are free (3 Dec 22:10: until 4 Dec 09:00).
GPU=${GPU:-2}; case "$GPU" in 2) ;; 0|1) [ "${BORROWED:-0}" = 1 ] || { echo "GPU must be 2 (from 20 Nov GPUs 0 and 1 are other people's; BORROWED=1 only when Gabriel has said one is free)"; exit 1; };; *) echo "GPU must be 2"; exit 1;; esac
D=${1:-/mnt/scratch/gabriel/htr/serve/parse-more}; DRAFT=${DRAFT:-16}
# NOREPEAT=10 (the default since 11 Dec; 0: off): Transformers' no-repeat rule as a logits processor
# (runs/htr/hub/logitsprocs/no_repeat_ngram.py, E98), written for vLLM's Model Runner V2, where it also holds for a
# draft's tokens. With it a request needs no repetition_detection and takes repetition penalty 1.0.
NOREPEAT=${NOREPEAT:-10}; PROCS=(); [ "$NOREPEAT" != 0 ] && { PROCS=(--logits-processors no_repeat_ngram:NoRepeatNGram); export NO_REPEAT_NGRAM=$NOREPEAT; }
SPEC=(); [ "$DRAFT" != 0 ] && SPEC=(--speculative-config "{\"method\": \"dflash\", \"model\": \"$D/dflash2\", \"num_speculative_tokens\": $DRAFT}")
# OMP: CPU threads for torch in vLLM's processes (1 and 4 read the same pages a second, E99)
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP:-4} PYTHONPATH=$PWD/runs/htr/hub/logitsprocs:/mnt/scratch/gabriel/models/nemotron-3.5-parse-repo/logitsprocs
# VENV: the vLLM environment. Without the vLLM main environment the project's own (29 Oct) serves the reader plain,
# as the model card's quick start does.
MAIN=/mnt/scratch/gabriel/envs/vllm_main; OLD=$PWD/packages/htr_train/envs/vllm/.venv
E=${VENV:-$MAIN}; [ -x $E/bin/vllm ] || E=$OLD
FAST=1; [ "$E" = "$OLD" ] && FAST=0
# COMPILE_ENC=1: the image encoder's layers compiled by torch.compile (vLLM's compile_mm_encoder).
# ENC_FA4=4: our vLLM plug-in (runs/htr/hub/vllm_patches) registers one attention class for the encoder: FlashAttention
#   4 on this card (vLLM picks it on capability 10.x only) and cuDNN's attention fed from the encoder's page bounds,
#   which FP8 attention runs on. COMPILE_ENC=0 ENC_FA4=0 gives vLLM as it is.
if [ $FAST = 1 ]; then COMPILE_ENC=${COMPILE_ENC:-1}; ENC_FA4=${ENC_FA4:-4}; else COMPILE_ENC=0; ENC_FA4=0; fi
export PYTHONPATH=$PWD/runs/htr/hub/vllm_patches:$PYTHONPATH COMPILE_ENC ENC_FA4
# FP8=mlp (default) | attn | all | 0: FP8 in the encoder (E99, measured 11 and 12 Dec on pool pages at 128 in flight):
#   attn  cuDNN FP8 attention with static scales                       10.3 pages/s, running text unchanged
#   mlp   attn + FP8 weights for the MLP's 54 linear layers             11.35, running text level with the base
#   all   attn + FP8 weights for all 108 encoder linear layers          12.1, more pages read slightly worse than better
# Only with the plug-in's class and with scales calibrated for this checkpoint in the model folder (SCALES). A caller that sets these server options itself in EXTRA keeps its own.
FP8=${FP8:-mlp}; SCALES=${SCALES:-$D/fp8_encoder_scales.json}
case "${EXTRA:-}" in *mm-encoder-attn*|*quantization-config*) FP8=0;; esac
# CALIBRATE=1 (default): a checkpoint without scales (a fine-tune) gets them first, by runs/htr/hub/fp8_calibrate.sh:
# a server of its own reads 2,000 pool pages, about 5 minutes, once a checkpoint. When that fails the checkpoint is
# served without FP8. CALIBRATE=0: never.
if [ "$ENC_FA4" = 4 ] && [ "$FP8" != 0 ] && [ ! -s "$SCALES" ] && [ "${CALIBRATE:-1}" = 1 ]; then
  echo "parse_serve: no FP8 scales for $D yet: calibrating (about 5 minutes; CALIBRATE=0 serves without FP8)"
  GPU=$GPU DRAFT=$DRAFT FRACTION=${FRACTION:-0.45} bash runs/htr/hub/fp8_calibrate.sh "$D" "" "$SCALES" || echo "parse_serve: the calibration failed: serving without FP8"
fi
if [ "$ENC_FA4" = 4 ] && [ "$FP8" != 0 ] && [ -s "$SCALES" ]; then
  case $FP8 in mlp) Q='--quantization-config {"targets":{"*model_encoder.encoder.layer.*.mlp.fc?":"fp8_per_tensor"}}';; all) Q='--quantization-config {"targets":{"*model_encoder.encoder.layer.*":"fp8_per_tensor"}}';; *) Q=;; esac
  EXTRA="--mm-encoder-attn-backend FLASHINFER --mm-encoder-attn-dtype fp8 --mm-encoder-fp8-scale-path $SCALES $Q ${EXTRA:-}"
else FP8=0; fi
echo "parse_serve: $E, compiled encoder $COMPILE_ENC, encoder attention class $ENC_FA4, FP8 in the encoder: $FP8"
# The compile cache is keyed by vLLM's own source and config, not by a plug-in's or by its multimodal settings: a
# registered attention class and each set of extra server options get a cache of their own. (11 Dec: with one shared
# cache a server loaded the graph compiled for FlashAttention 2 and ran that, 5 % slower, while logging 4.)
CACHE=/mnt/scratch/gabriel/htr/vllm_cache_compile_enc; [ "$ENC_FA4" = 4 ] && CACHE=${CACHE}_oot4
[ -n "${EXTRA:-}" ] && CACHE=${CACHE}_$(printf %s "$EXTRA" | md5sum | cut -c1-8)
MODE=0; ENC=false; [ "$COMPILE_ENC" = 1 ] && { MODE=3; ENC=true; export VLLM_CACHE_ROOT=$CACHE; }
# The decode CUDA graphs' sizes in tokens: a decode batch is (pages decoding) x (1 + draft length) tokens, and a batch
# above the largest size runs without a graph (vLLM docs, design/cuda_graphs.md), so the sizes follow SEQS and DRAFT.
q=$((1 + DRAFT)); CGS=
for n in 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 ${SEQS:-64}; do [ $n -le ${SEQS:-64} ] && CGS="$CGS $n $((n * q))"; done
CGS="[$(printf '%s\n' $CGS | sort -n -u | paste -s -d,)]"
# nvcc lives inside the vLLM environment (a pip package), not on the path: with CUDA_HOME set, vLLM stops reporting the
# FlashInfer and DeepGEMM kernels as disabled (18 Nov)
export CUDA_HOME=$E/lib/python3.12/site-packages/nvidia/cu13; export PATH=$CUDA_HOME/bin:$E/bin:$PATH
# MMCACHE: GB of vLLM's cache of preprocessed pages; 0 since E99 (every page is sent once).
exec $E/bin/vllm serve $D --served-model-name nemotron-parse --trust-remote-code --host 127.0.0.1 --port ${PORT:-8011} --dtype bfloat16 \
  --max-model-len 16384 --max-num-seqs ${SEQS:-64} --max-num-batched-tokens 32768 --gpu-memory-utilization ${FRACTION:-0.45} \
  --no-enable-prefix-caching --mm-processor-cache-gb ${MMCACHE:-0} --enable-chunked-prefill --async-scheduling \
  --attention-config "${ATTN:-{\"backend\": \"FLASH_ATTN\", \"flash_attn_version\": 3\}}" \
  --compilation-config "{\"mode\": $MODE, \"compile_mm_encoder\": $ENC, \"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": $CGS}" \
  "${SPEC[@]}" "${PROCS[@]}" ${EXTRA:-}  # EXTRA: more server options, split on spaces
