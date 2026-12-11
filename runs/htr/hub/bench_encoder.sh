#!/bin/bash
# CURATION E99: vLLM's stage benchmark of the image pipeline (`vllm bench mm-processor`, docs/benchmarking/cli.md):
# CPU preprocessing and the encoder's forward pass, on synthetic images of our page size (2048 high, 1394 wide).
#   GPU=0 NAME=flashinfer bash runs/htr/hub/bench_encoder.sh --mm-encoder-attn-backend FLASHINFER
#   PLUGINS: a folder of vLLM plug-ins to load (runs/htr/hub/vllm_patches for the compiled encoder).
#   CC: the compilation config (default: parse_serve.sh's, no torch.compile). SIZE: "(height, width, 1)".
# The report needs pandas, kept beside the vLLM environment in /mnt/scratch/gabriel/envs/vllm_bench_extra.
# On GPU 0 or 1 (another person's card, borrowed while idle) it starts only when no process is on the card; a run is
# about 90 seconds.
cd /home/gabriel/Desktop/diffu2 || exit 1
O=${OUT:-/mnt/scratch/gabriel/htr/bench_serve}; NAME=${NAME:-default}; GPU=${GPU:-2}
R=${READER:-/mnt/scratch/gabriel/htr/hub_stage_1211/reader}; E=$PWD/packages/htr_train/envs/vllm/.venv
CC=${CC:-'{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8, 16]}'}
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)
for _ in $(seq 1 12); do [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" = 0 ] && break; sleep 5; done
[ "$GPU" != 2 ] && [ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "^$uuid")" -gt 0 ] && { echo "GPU $GPU is in use: not started"; exit 2; }
export CUDA_HOME=$E/lib/python3.12/site-packages/nvidia/cu13; export PATH=$CUDA_HOME/bin:$E/bin:$PATH
PYTHONPATH=/mnt/scratch/gabriel/envs/vllm_bench_extra${PLUGINS:+:$PLUGINS} CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 timeout 900 $E/bin/vllm bench mm-processor --model $R \
  --trust-remote-code --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.5 --no-enable-prefix-caching \
  --attention-config '{"backend": "FLASH_ATTN", "flash_attn_version": 3}' --compilation-config "$CC" \
  --dataset-name random-mm --num-prompts ${PROMPTS:-40} --num-warmups 5 --random-input-len 8 --output-len 8 \
  --random-mm-base-items-per-request 1 --random-mm-num-mm-items-range-ratio 0.0 --random-mm-limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --random-mm-bucket-config "{${SIZE:-(2048, 1394, 1)}: 1.0}" --metric-percentiles 50,90 --output-json $O/mmproc_$NAME.json --disable-tqdm "$@" > $O/mmproc_$NAME.txt 2>&1
code=$?
echo "$NAME (exit $code): $(grep -E 'apply_hf_processor_ms|preprocessor_total_ms|encoder_forward_ms' $O/mmproc_$NAME.txt | awk '{printf "%s median %s; ", $1, $3}')$(grep -m1 -o 'Using AttentionBackendEnum[A-Z_.]* for MMEncoderAttention' $O/mmproc_$NAME.txt)"
