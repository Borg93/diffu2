#!/bin/bash
# CURATION E99: a second vLLM environment with vLLM main of 11 Dec 2026 (81444e56e, 0.35.0rc1.dev833; PyTorch 2.14.0,
# the version vLLM main and 0.35.0 pin: PyTorch 2.15.0 is out but no vLLM build takes it), beside the project's own
# (packages/htr_train/envs/vllm, fa3b9d137 of 29 Oct), which the queued jobs use and which is not touched.
#   bash runs/htr/hub/vllm_main_env.sh      then: VENV=/mnt/scratch/gabriel/envs/vllm_main bash runs/htr/parse_serve.sh ...
# Three things this driver (580.196.07, CUDA 13.0) needs that the wheel does not bring:
# 1. its FlashAttention 2 library holds PTX from a newer toolkit ("the provided PTX was compiled with an unsupported
#    toolchain" at the first attention call): the library of the project's environment is put in its place (the
#    wheel's own is kept beside it as _vllm_fa2_C.abi3.so.main);
# 2. FlashInfer builds a kernel at start and its link fails ("cannot find -lcudart"): the link name is added;
# 3. FlashInfer's prebuilt kernels for cu130.
E=${1:-/mnt/scratch/gabriel/envs/vllm_main}; OLD=/home/gabriel/Desktop/diffu2/packages/htr_train/envs/vllm/.venv
SP=$E/lib/python3.12/site-packages
uv venv -q -p 3.12 $E
uv pip install -q -p $E/bin/python "vllm @ https://wheels.vllm.ai/81444e56e051fa540c533d01841c09a9f826c3c0/vllm-0.35.0rc1.dev833%2Bg81444e56e-cp38-abi3-manylinux_2_28_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
uv pip install -q -p $E/bin/python "flashinfer-jit-cache==0.7.6.post1" --extra-index-url https://flashinfer.ai/whl/cu130 --index-strategy unsafe-best-match
[ -f $SP/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so.main ] || mv $SP/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so $SP/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so.main
cp $OLD/lib/python3.12/site-packages/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so $SP/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so
ln -sfn libcudart.so.13 $SP/nvidia/cu13/lib/libcudart.so
uv pip list -p $E/bin/python | grep -i "^vllm \|^torch \|^transformers \|flashinfer-python"
# The FlashAttention 4 code of this vLLM, for the older vLLM's plug-in (FA4_CODE, vllm_patches/fa4_kernel_code.py)
D=/mnt/scratch/gabriel/htr/fa4_kernel_code_81444e56e
[ -d $D ] || { mkdir -p $D && cp -r $SP/vllm/vllm_flash_attn/cute $D/cute && cp $SP/vllm/vllm_flash_attn/flash_attn_interface.py $D/; }
