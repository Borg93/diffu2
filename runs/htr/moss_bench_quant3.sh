#!/bin/bash
# 30 Nov 13:35, after moss_bench_quant2.sh: the two stacks that drew nothing under regional compile, without it
# (row-wise FP8: Triton has no fp8e4nv operand, "Unsupported lhs dtype"; MXFP8 with fp8_fa_sm120: "BooleanAtom not
# allowed" when the FP8 attention is traced), and MXFP8 with SageAttention without compile (is compile needed at all:
# stack_mxfp8_sage drew a page in 36 s with it). On GPU 2 once after_reboot.sh has started the pool read, which is
# paused for this and started again after; then the read-back of every SGLang run again. Log: moss_bench_quant.log
cd /home/gabriel/Desktop/diffu2 || exit 1
log() { echo "[$(date '+%F %T')] $*"; }
B=/mnt/scratch/gabriel/moss_bench; O=$B/set40/out
until grep -q "pool read started" runs/htr/after_reboot.log 2>/dev/null; do sleep 60; done
sleep 120; log "pausing the pool read: pool_v4 $(wc -l < runs/htr/curate/pool_read/pool_v4_vllm.jsonl) pages"
tmux kill-session -t =poolread 2>/dev/null; tmux kill-window -t htr:parse2 2>/dev/null; sleep 45
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:/mnt/scratch/gabriel/envs/sglang_moss/bin:$PATH
cudnn='"attention_backend": "torch_cudnn_sdpa"'; fp8a='"attention_backend": "fp8_fa_sm120"'; sage='"attention_backend": "sage_attn"'
gs='{"guidance_stop": 0.5, "page_seeds": true}'
for row in "stack_fp8_rowwise_eager|fp8_rowwise|$cudnn|sglang_moss" \
           "stack_mxfp8_fp8attn_eager|mxfp8|$fp8a|sglang_moss" \
           "stack_mxfp8_sage_eager|mxfp8|$sage|attn_sm120"; do
  IFS='|' read -r kind p attn env <<< "$row"
  server="{\"disable_autocast\": true, $attn, \"component_attention_backends\": {\"text_encoder\": \"torch_sdpa\"}}"
  log "sglang $kind: $server $gs precision $p"
  ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2; done > $O/sglang_$kind.mem ) & watch=$!
  DIFFU_SGLANG_DIT_PRECISION=$p PYTHONPATH=$PWD/runs/htr/moss_bench SGLANG_EXTERNAL_MODEL_PACKAGE=diffu_sglang_moss timeout 5400 /mnt/scratch/gabriel/envs/$env/bin/python $B/sglang_bench.py \
      /mnt/scratch/gabriel/models/moss/hf-diffu-moss-above $O/captured12 $O/sglang_$kind "$server" "$gs" > $O/sglang_$kind.log 2>&1 \
    && log "sglang $kind done; peak $(sort -n $O/sglang_$kind.mem | tail -n 1) MiB; seconds $(grep '^{"page' $O/sglang_$kind.log | python3 -c "import sys,json;print([json.loads(l).get('seconds') for l in sys.stdin])")" \
    || log "sglang $kind FAILED: $(grep -v '^ *$' $O/sglang_$kind.log | tail -n 5 | cut -c1-400)"
  kill $watch 2>/dev/null; sleep 10
done
log "read-back of every SGLang run"
timeout 3600 uv run python runs/htr/moss_bench/score_sglang.py cuda > $O/scores.log 2>&1 && log "scores: $(grep CER $O/scores.log | tr '\n' ';')" || log "scores FAILED: $(tail -n 4 $O/scores.log | cut -c1-400)"
log "finished (quant3)"
sleep 30; tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
