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
regional=', "enable_torch_compile": true, "regional_compile": true'
gs='"guidance_stop": 0.5, "page_seeds": true'
# 30 Nov 13:50, added: on the 36 s stack (MXFP8, SageAttention, regional compile): 24 and 20 steps, guidance stopped at
# 0.4, and SageAttention without MXFP8 (which of the two moves the page); then the winner and the plain seeded bf16
# run on all 40 captured pages (folders sglang40_*), for a read-back on more than 12 pages.
# 14:10, added after the first read-back (guidance stopped at 0.5 reads 1.4 points worse than guiding every step, on
# 10 of 12 pages): the 36 s stack with guidance stopped at 0.75 and not at all, and plain bf16 guiding every step with
# our seeds (the reference with no loss), on 12 pages and the last two on all 40.
# kind | precision (none = bf16) | attention | compile | sampling | python env | captured pages
for row in "sglang_stack_fp8_rowwise_eager|fp8_rowwise|$cudnn||{$gs}|sglang_moss|captured12" \
           "sglang_stack_mxfp8_fp8attn_eager|mxfp8|$fp8a||{$gs}|sglang_moss|captured12" \
           "sglang_stack_mxfp8_sage_eager|mxfp8|$sage||{$gs}|attn_sm120|captured12" \
           "sglang_stack_bf16_sage|none|$sage|$regional|{$gs}|attn_sm120|captured12" \
           "sglang_stack_mxfp8_sage_steps24|mxfp8|$sage|$regional|{$gs, \"num_inference_steps\": 24}|attn_sm120|captured12" \
           "sglang_stack_mxfp8_sage_steps20|mxfp8|$sage|$regional|{$gs, \"num_inference_steps\": 20}|attn_sm120|captured12" \
           "sglang_stack_mxfp8_sage_stop04|mxfp8|$sage|$regional|{\"guidance_stop\": 0.4, \"page_seeds\": true}|attn_sm120|captured12" \
           "sglang_stack_mxfp8_sage_stop075|mxfp8|$sage|$regional|{\"guidance_stop\": 0.75, \"page_seeds\": true}|attn_sm120|captured12" \
           "sglang_stack_mxfp8_sage_stop10|mxfp8|$sage|$regional|{\"guidance_stop\": 1.0, \"page_seeds\": true}|attn_sm120|captured12" \
           "sglang_seeded_bf16_stop10|none|$cudnn||{\"guidance_stop\": 1.0, \"page_seeds\": true}|sglang_moss|captured12" \
           "sglang40_stack_mxfp8_sage|mxfp8|$sage|$regional|{$gs}|attn_sm120|captured" \
           "sglang40_stack_mxfp8_sage_stop075|mxfp8|$sage|$regional|{\"guidance_stop\": 0.75, \"page_seeds\": true}|attn_sm120|captured" \
           "sglang40_seeded_bf16_stop10|none|$cudnn||{\"guidance_stop\": 1.0, \"page_seeds\": true}|sglang_moss|captured" \
           "sglang40_seeded_bf16|none|$cudnn||{$gs}|sglang_moss|captured"; do
  IFS='|' read -r kind p attn comp extra env pages <<< "$row"
  server="{\"disable_autocast\": true, $attn, \"component_attention_backends\": {\"text_encoder\": \"torch_sdpa\"}$comp}"
  [ -n "$comp" ] && ext=moss_bench_ext || ext=diffu_sglang_moss
  [ $p = none ] && prec= || prec=$p
  log "$kind: $server $extra ${prec:+precision $prec}"
  ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2; done > $O/$kind.mem ) & watch=$!
  ${prec:+env DIFFU_SGLANG_DIT_PRECISION=$prec} env PYTHONPATH=$PWD/runs/htr/moss_bench SGLANG_EXTERNAL_MODEL_PACKAGE=$ext timeout 7200 /mnt/scratch/gabriel/envs/$env/bin/python $B/sglang_bench.py \
      /mnt/scratch/gabriel/models/moss/hf-diffu-moss-above $O/$pages $O/$kind "$server" "$extra" > $O/$kind.log 2>&1 \
    && log "$kind done; peak $(sort -n $O/$kind.mem | tail -n 1) MiB; seconds $(grep '^{"page' $O/$kind.log | python3 -c "import sys,json;print([json.loads(l).get('seconds') for l in sys.stdin])")" \
    || log "$kind FAILED: $(grep -v '^ *$' $O/$kind.log | tail -n 5 | cut -c1-400)"
  kill $watch 2>/dev/null; sleep 10
done
log "read-back of every SGLang run"
timeout 3600 uv run python runs/htr/moss_bench/score_sglang.py cuda > $O/scores.log 2>&1 && log "scores: $(grep CER $O/scores.log | tr '\n' ';')" || log "scores FAILED: $(tail -n 4 $O/scores.log | cut -c1-400)"
SCORE_PAGES=40 timeout 3600 uv run python runs/htr/moss_bench/score_sglang.py cuda > $O/scores40.log 2>&1 && log "scores, 40 pages: $(grep CER $O/scores40.log | tr '\n' ';')" || log "scores40 FAILED: $(tail -n 4 $O/scores40.log | cut -c1-400)"
log "finished (quant3)"
sleep 30; tmux new-session -d -s poolread "SERVE=/mnt/scratch/gabriel/htr/serve/parse-selftrain2-draftv1 SEQS=128 DRAFT=16 bash runs/htr/pool_rest_read.sh 2>&1 | tee -a runs/htr/pool_rest_read.log"; log "pool read started again"
