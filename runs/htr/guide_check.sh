#!/bin/bash
# 3 Dec: docs/INFERENCE.md section 13, "Setting up the SGLang environment", followed as written in a fresh folder: the
# section's own bash block is cut out of the document and run from the repository's folder with its two placeholders
# filled in (<sglang-env>, <src>), nothing else changed (CPU only: the build needs nvcc, not the GPU). Then the
# plugin's tests with that environment's Python. First run, 07:56: step 1 as it then stood failed (sglang 0.5.23 asks
# for a beta of flash-attn-4; the step lacked --prerelease=allow), and the clone of SageAttention was not held at the
# commit measured: both mended in the document before this run. The GPU half is guide_check_gpu.sh.
# Log: runs/htr/guide_check.log
cd /home/gabriel/Desktop/diffu2 || exit 1
exec >> runs/htr/guide_check.log 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
ENV=/mnt/scratch/gabriel/envs/guide_check; SRC=/mnt/scratch/gabriel/src/guide_check; BLOCK=$SRC/setup_block.sh
rm -rf $ENV $SRC; mkdir -p $SRC
awk '/^### Setting up the SGLang environment/{inside=1} inside&&/^```bash/{block=1; next} block&&/^```/{exit} block' docs/INFERENCE.md \
  | sed "s|<sglang-env>|$ENV|g; s|<src>|$SRC|g" > $BLOCK
log "the document's block, placeholders filled in ($(wc -l < $BLOCK) lines, document at $(git log -1 --format=%h -- docs/INFERENCE.md)$(git diff --quiet -- docs/INFERENCE.md || echo ' + uncommitted changes')):"
cat $BLOCK
log "running it"
began=$(date +%s)
if bash -ex $BLOCK; then log "the block ran to its end in $(( $(date +%s) - began )) s"; else log "FAILED: the block stopped (see the last command above)"; exit 1; fi
log "versions: $(cd /tmp && uv pip list --python $ENV/bin/python 2>/dev/null | grep -i -E '^(sglang|sglang-kernel|torch|torchvision|diffusers|transformers|triton|sageattention|flash-attn-4|kernels|safetensors|mooncake[a-z0-9-]*) ' | tr -s ' ' | tr '\n' ';')"
log "against the list: $(cd /tmp && uv pip freeze --python $ENV/bin/python 2>/dev/null | grep -v '^-e \|file://' | sort > $SRC/freeze.txt; grep -v '^#' /home/gabriel/Desktop/diffu2/packages/sglang_moss/requirements-sglang-0.5.23-cu130.txt | sort > $SRC/list.txt; echo "installed and not in the list: $(comm -23 $SRC/freeze.txt $SRC/list.txt | tr '\n' ' '); in the list and not installed: $(comm -13 $SRC/freeze.txt $SRC/list.txt | tr '\n' ' ')")"
log "SageAttention: commit $(git -C $SRC/SageAttention rev-parse --short HEAD), built for $(cd /tmp && CUDA_VISIBLE_DEVICES= $ENV/bin/python -c "import sageattention, glob, os; print(sorted(os.path.basename(f) for f in glob.glob(os.path.dirname(sageattention.__file__) + '/*.so')))" 2>&1 | tail -n 1)"
log "the plugin's tests with this environment"
DIFFU_SGLANG_PYTHON=$ENV/bin/python CUDA_VISIBLE_DEVICES= RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run pytest packages/sglang_moss/tests -q -p no:cacheprovider 2>&1 | sed -E 's/\x1b\[[0-9;]*m//g' | grep -E "passed|failed|skipped|error" | grep -v "were passed" | tail -n 3
log "finished (guide check, CPU half)"
