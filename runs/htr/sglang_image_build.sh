#!/bin/bash
# 3 Dec: the SGLang image (.docker/sglang.dockerfile) built on this machine, CPU only, and looked at without a GPU:
# it imports as the image's user under a read-only root, Mooncake's engine finds its libraries, the two compilers are
# the ones the measurements compiled with. Nothing is pushed. The GPU check is sglang_image_gpu.sh.
# Log: runs/htr/sglang_image_build.log
cd /home/gabriel/Desktop/diffu2 || exit 1
exec >> runs/htr/sglang_image_build.log 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
log "building diffu-sglang:dev from $(git rev-parse --short HEAD)$(git diff --quiet -- .docker/sglang.dockerfile packages/sglang_moss || echo ' + uncommitted changes')"
began=$(date +%s)
nice -n 10 docker buildx build -f .docker/sglang.dockerfile --platform linux/amd64 --progress=plain \
    --build-arg BUILD_DATE=$(date -u +%FT%TZ) --build-arg VCS_REF=$(git rev-parse HEAD) --build-arg VERSION=$(git describe --always) \
    --build-arg MAX_JOBS=8 -t diffu-sglang:dev --load . \
  && log "built in $(( $(date +%s) - began )) s: $(docker image inspect diffu-sglang:dev --format '{{.Id}} {{.Size}}' | awk '{printf "%s, %.1f GB", substr($1, 8, 12), $2 / 1e9}')" \
  || { log "BUILD FAILED after $(( $(date +%s) - began )) s"; exit 1; }
run() { docker run --rm --read-only --tmpfs /tmp:exec --network none diffu-sglang:dev "$@"; }
log "as the image's user, read-only root, no GPU: $(run bash -c 'id -u; python -c "import torch, sageattention, diffu_sglang_moss, sglang; print(\"imports ok; torch\", torch.__version__, \"sglang\", sglang.__version__)"' 2>&1 | grep -v -i warn | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
log "Mooncake's engine (it imports only on a GPU host: it links the driver's libcuda.so.1); libraries it does not find here: $(run bash -c 'ldd /opt/venv/lib/python3.12/site-packages/mooncake/engine.so | grep "not found" | tr -s " \t" " " | tr "\n" ";"' 2>&1 | cut -c1-300)"
log "compilers: $(run bash -c 'nvcc --version | tail -n 2 | tr "\n" " "; c++ --version | head -n 1; echo CUDA_HOME=$CUDA_HOME; ls $CUDA_HOME/lib64/libcudart.so' 2>&1 | tr '\n' ' ' | cut -c1-400)"
log "sglang serve: $(run sglang serve --model-type diffusion --help 2>&1 | grep -c -E -- '--(disagg-role|attention-backend|disagg-p2p-hostname)') of 3 options found in its help"
log "the packages against the list: $(run bash -c 'python -m pip --version > /dev/null 2>&1 && python -m pip freeze 2>/dev/null | wc -l || ls /opt/venv/lib/python3.12/site-packages | grep -c dist-info') installed"
log "finished (image build)"
