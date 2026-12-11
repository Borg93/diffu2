#!/bin/bash
# CURATION E50: our Nemotron Parse checkpoint served by vLLM as the model's repository documents (native Parse, DFlash2
# draft, its repetition-stop processor). GPU=1|2 PORT=8011 FRACTION=0.45 SEQS=64 DRAFT=16 (0: no draft) bash runs/htr/parse_serve.sh [MODEL_DIR]
cd /home/gabriel/Desktop/diffu2 || exit 1
# BORROWED=1 allows GPU 0 or 1 for a time Gabriel has said they are free (3 Dec 22:10: until 4 Dec 09:00).
GPU=${GPU:-2}; case "$GPU" in 2) ;; 0|1) [ "${BORROWED:-0}" = 1 ] || { echo "GPU must be 2 (from 20 Nov GPUs 0 and 1 are other people's; BORROWED=1 only when Gabriel has said one is free)"; exit 1; };; *) echo "GPU must be 2"; exit 1;; esac
D=${1:-/mnt/scratch/gabriel/htr/serve/parse-more}; DRAFT=${DRAFT:-16}
# NOREPEAT=10 (the default since 11 Dec; 0: off): Transformers' no-repeat rule as a logits processor
# (runs/htr/hub/logitsprocs/no_repeat_ngram.py, E98), written for vLLM's Model Runner V2, where it also holds for a
# draft's tokens. With it a request needs no repetition_detection and takes repetition penalty 1.0.
NOREPEAT=${NOREPEAT:-10}; PROCS=(); [ "$NOREPEAT" != 0 ] && { PROCS=(--logits-processors no_repeat_ngram:NoRepeatNGram); export NO_REPEAT_NGRAM=$NOREPEAT; }
SPEC=(); [ "$DRAFT" != 0 ] && SPEC=(--speculative-config "{\"method\": \"dflash\", \"model\": \"$D/dflash2\", \"num_speculative_tokens\": $DRAFT}")
# OMP: CPU threads for torch in vLLM's processes (4 since E50; vLLM's own advice for serving is 1, see E99)
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP:-4} PYTHONPATH=$PWD/runs/htr/hub/logitsprocs:/mnt/scratch/gabriel/models/nemotron-3.5-parse-repo/logitsprocs
# MMCACHE: GB of vLLM's cache of preprocessed pages; 0 since E99 (every page is sent once: 3.49 against 3.34 pages/s
# one at a time, the same under load).
# Serving patches, loaded as a vLLM plug-in from runs/htr/hub/vllm_patches (E99):
# COMPILE_ENC=1: the image encoder's layers compiled by torch.compile (vLLM's compile_mm_encoder; our build needs the
#   fix of vLLM issue 63414 for it); its compile cache is kept apart.
# ENC_FA4=1: FlashAttention 4 for the encoder on this card (vLLM's gate refuses it on capability 12.0; the kernel exists).
# On by default since 11 Dec (Gabriel's yes; +5 to 6 % pages a second under load, same CER): in the project's own
# environment, when the folder of newer FlashAttention 4 code is there (FA4_CODE: without it packed pages fault in this
# vLLM), the encoder is compiled and runs FlashAttention 4. COMPILE_ENC=0 ENC_FA4=0 gives the server as it was.
FA4_DIR=/mnt/scratch/gabriel/htr/fa4_kernel_code_81444e56e; ON=0
[ -z "${VENV:-}" ] && [ -f $FA4_DIR/cute/__init__.py ] && { ON=1; [ "${ENC_FA4:-1}" = 1 ] && : "${FA4_CODE:=$FA4_DIR}"; }
export PYTHONPATH=$PWD/runs/htr/hub/vllm_patches:$PYTHONPATH COMPILE_ENC=${COMPILE_ENC:-$ON} ENC_FA4=${ENC_FA4:-$ON} FA4_CODE=${FA4_CODE:-}
# The compile cache is keyed by vLLM's own source and config, not by a plug-in's: a registered attention class
# (ENC_FA4=3|4) changes what the compiled encoder layer calls, so it gets a cache of its own. (11 Dec: with one shared
# cache ENC_FA4=3 loaded the graph compiled for FlashAttention 2 and ran that, 5 % slower, while logging 4.)
CACHE=/mnt/scratch/gabriel/htr/vllm_cache_compile_enc; case "$ENC_FA4" in 3|4) CACHE=${CACHE}_oot$ENC_FA4;; esac
# Extra server options (EXTRA: an encoder attention backend or dtype, a draft setting) can change the graph as well,
# and vLLM's multimodal settings are not part of its cache key: each set of extra options gets its own cache too.
[ -n "${EXTRA:-}" ] && CACHE=${CACHE}_$(printf %s "$EXTRA" | md5sum | cut -c1-8)
MODE=0; ENC=false; [ "$COMPILE_ENC" = 1 ] && { MODE=3; ENC=true; export VLLM_CACHE_ROOT=$CACHE; }
# nvcc lives inside the vLLM environment (a pip package), not on the path: with CUDA_HOME set, vLLM stops reporting the
# FlashInfer and DeepGEMM kernels as disabled (18 Nov)
# VENV: another vLLM environment (E99: /mnt/scratch/gabriel/envs/vllm_main holds vLLM main of 11 Dec)
# CGS: the decode CUDA graphs' sizes in tokens. A decode batch is (pages decoding) x (1 + draft length) tokens and a
# batch above the largest size runs without a graph (vLLM docs, design/cuda_graphs.md: "If no graph fits ... eager
# execution"). The fixed list is E50's: 64 pages at draft 16 (1,088 tokens), so 128 in flight or draft 32 left part of
# the decoding without a graph. CG=seqs (11 Dec, E99, being measured) sizes the graphs for SEQS pages at this DRAFT.
CGS='[1, 2, 4, 8, 16, 17, 32, 34, 64, 68, 128, 136, 256, 272, 512, 544, 1024, 1088]'
if [ "${CG:-}" = seqs ]; then
  q=$((1 + DRAFT)); CGS=
  for n in 1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 ${SEQS:-64}; do [ $n -le ${SEQS:-64} ] && CGS="$CGS $n $((n * q))"; done
  CGS="[$(printf '%s\n' $CGS | sort -n -u | paste -s -d,)]"
fi
E=${VENV:-$PWD/packages/htr_train/envs/vllm/.venv}; export CUDA_HOME=$E/lib/python3.12/site-packages/nvidia/cu13; export PATH=$CUDA_HOME/bin:$E/bin:$PATH
exec $E/bin/vllm serve $D --served-model-name nemotron-parse --trust-remote-code --host 127.0.0.1 --port ${PORT:-8011} --dtype bfloat16 \
  --max-model-len 16384 --max-num-seqs ${SEQS:-64} --max-num-batched-tokens 32768 --gpu-memory-utilization ${FRACTION:-0.45} \
  --no-enable-prefix-caching --mm-processor-cache-gb ${MMCACHE:-0} --enable-chunked-prefill --async-scheduling \
  --attention-config "${ATTN:-{\"backend\": \"FLASH_ATTN\", \"flash_attn_version\": 3\}}" \
  --compilation-config "{\"mode\": $MODE, \"compile_mm_encoder\": $ENC, \"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": $CGS}" \
  "${SPEC[@]}" "${PROCS[@]}" ${EXTRA:-}  # EXTRA: more server options, split on spaces; the repository's repetition-stop processor is written for the older runner: this vLLM refuses it (E51)
