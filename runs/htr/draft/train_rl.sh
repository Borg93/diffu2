#!/bin/bash
# 8 Dec (Gabriel: "Yes do it"): the DFlash2 draft trained again for the published reader (the RL one), warm from the
# published draft (v1_b), on the same 4,000 + 200 pages as v1 but with the published reader's own answers.
#   1. the reader (no draft) in vLLM reads the v1 train and val pages: its answers
#   2. the training cache: page, answer and the reader's states (make_cache.py, 4 shards side by side)
#   3. two arms, 3 epochs: a LR 1e-4, b LR 3e-4 (v1_b's)
#   4. each arm and the published draft measured on the val cache (measure.sh: acceptance in vLLM's way)
#   5. the best in vLLM on the 200 test pages, 1 / 8 / 64 in flight (speed_bench.py), a fresh server each
# GPU 2 only; the pool_v2 re-read is stopped before and started again after (pool_v2_resume.sh).
#   tmux new -d -s gpu2 "bash runs/htr/draft/train_rl.sh"     Log: /mnt/scratch/gabriel/htr/draft/rl.log
cd /home/gabriel/Desktop/diffu2 || exit 1
D=/mnt/scratch/gabriel/htr/draft; V=$D/sets/v1; N=$D/sets/rl; mkdir -p $N $D/runs/rl
READER=/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader; OLD=$READER/dflash2/model.safetensors
log() { echo "[$(date '+%F %T')] $*" | tee -a $D/rl.log; }
serve() {  # serve DIR DRAFT
  tmux kill-window -t htr:draftsrv 2>/dev/null; sleep 5
  tmux new-window -d -t htr -n draftsrv "GPU=2 PORT=8013 FRACTION=0.85 SEQS=128 DRAFT=$2 bash runs/htr/parse_serve.sh $1 2>&1 | tee $D/runs/rl/serve.log"
  until curl -s -m 2 http://127.0.0.1:8013/v1/models > /dev/null 2>&1; do sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x draftsrv || { log "FAILED server"; exit 1; }; done
}

if [ "${FROM:-1}" -le 1 ]; then
log "1. answers of the published reader"
for s in train val; do cp -n $V/$s.jsonl $V/$s.meta.jsonl $N/; done
serve $READER 0
for s in train val; do  # the pages as files named by id; speed_bench.py writes id and raw (8 Dec 15:06: parse_vllm_pool_read.py
  # wants the label in each row, which these sets do not carry: every request failed in its thread, 0 answers)
  mkdir -p $N/$s.images
  python3 -I -c "import json,os,sys; [os.path.lexists(f'{sys.argv[3]}/{json.loads(m)[\"id\"]}.jpg') or os.symlink(json.loads(r)['images'][0], f'{sys.argv[3]}/{json.loads(m)[\"id\"]}.jpg') for r, m in zip(open(sys.argv[1]).read().split(chr(10))[:-1], open(sys.argv[2]).read().split(chr(10))[:-1], strict=True)]" $N/$s.jsonl $N/$s.meta.jsonl $N/$s.images
  OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8013/v1 $N/$s.images $N/$s.reads.jsonl 128 2>&1 | tail -n 1
  python3 -I -c "import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]).read().split(chr(10)) if l]; open(sys.argv[2],'w').write(''.join(json.dumps({'id': r['id'], 'raw': r['raw'].replace('</s>','').replace('<s>','').replace('<pad>',''), 'finish': r['finish']}, ensure_ascii=False)+chr(10) for r in rows))" $N/$s.reads.jsonl $N/$s.answers.jsonl
  log "$s: $(wc -l < $N/$s.answers.jsonl) answers"
  [ "$(wc -l < $N/$s.answers.jsonl)" -ge $(( $(wc -l < $N/$s.jsonl) * 9 / 10 )) ] || { log "FAILED: too few answers"; exit 1; }
done
tmux kill-window -t htr:draftsrv; sleep 10

log "2. the training cache"
PY=packages/htr_train/envs/nemotron_parse/.venv/bin/python; T=$D/tables/published-rl
for start in 0 1000 2000 3000; do
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 $PY runs/htr/draft/make_cache.py --reader $READER --out $D/cache/rl_train4000 --tables $T \
    --pages $N/train.jsonl --answers $N/train.answers.jsonl --start $start --limit 1000 > $D/cache_rl_train_$start.log 2>&1 &
  [ $start = 0 ] && sleep 120  # the first writes the target tables
done
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 $PY runs/htr/draft/make_cache.py --reader $READER --out $D/cache/rl_val200 --tables $T \
  --pages $N/val.jsonl --answers $N/val.answers.jsonl --limit 200 > $D/cache_rl_val.log 2>&1 &
wait
log "cache: $(ls $D/cache/rl_train4000 | grep -c ckpt) train, $(ls $D/cache/rl_val200 | grep -c ckpt) val"

fi  # FROM=3: the answers and the cache are there (8 Dec 15:32: the first try failed at step 3)
T=$D/tables/published-rl
log "3. training, two arms"
for arm in "a 1e-4" "b 3e-4"; do
  set -- $arm; O=$D/runs/rl_$1
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 /mnt/scratch/gabriel/envs/automodel/bin/python runs/htr/draft/train_draft.py -c runs/htr/draft/dflash2_parse.yaml --export $O/dflash2 \
    --recipe_args.target_model_name_or_path $T --recipe_args.init_draft_path $OLD --recipe_args.train_cache_path $D/cache/rl_train4000 --recipe_args.val_cache_path $D/cache/rl_val200 \
    --recipe_args.output_dir $O --checkpoint.checkpoint_dir $O/checkpoints --recipe_args.save_checkpoint_every_epoch true \
    --recipe_args.num_epochs 3 --optimizer.lr $2 --recipe_args.num_anchors 64 --recipe_args.log_every_steps 200 > $O.log 2>&1 &
done
wait
for arm in a b; do [ -s $D/runs/rl_$arm/dflash2/model.safetensors ] || { log "FAILED: arm $arm made no draft"; exit 1; }; log "arm $arm: $(grep -a -o 'Finished epoch [0-9]/3.\{0,120\}' $D/runs/rl_$arm.log | tr '\n' ';')"; done

log "4. acceptance on the val cache"
for W in $OLD $D/runs/rl_a/dflash2/model.safetensors $D/runs/rl_b/dflash2/model.safetensors; do
  TARGET=$T bash runs/htr/draft/measure.sh $W $D/cache/rl_val200 2>&1 | tee -a $D/runs/rl/measure.log | grep -E 'SERVING' | grep '"k": 16' | cut -c1-300
done
log "measured"

log "5. speed in vLLM, the best arm"
best=$(for arm in a b; do grep -a -o 'val_accept_len=[0-9.]*' $D/runs/rl_$arm.log | tail -n 1 | sed "s/.*=/$arm /"; done | sort -k2 -n -r | head -n 1 | cut -d' ' -f1)
log "best arm by val_accept_len: $best"
R=$D/runs/rl/reader_new; mkdir -p $R/dflash2
for f in $READER/*; do [ "$(basename $f)" = dflash2 ] || ln -sfn $f $R/; done
cp $D/runs/rl_$best/dflash2/* $R/dflash2/
for k in 16 8; do
  for c in 1 8 64; do
    serve $R $k
    line=$(OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8013/v1 runs/htr/test_read_old_pipeline/images $D/runs/rl/reads_k${k}_c$c.jsonl $c /mnt/scratch/gabriel/htr/speed_1208/warm 2>>$D/runs/rl/bench.err | tail -n 1)
    echo "{\"reader\": \"published, vLLM, new draft rl_$best, $k drafted\", ${line#\{}" | tee -a $D/runs/rl/speed.jsonl
    curl -s http://127.0.0.1:8013/metrics | grep -E '^vllm:spec_decode_num_(accepted_tokens|drafts)_total' > $D/runs/rl/spec_k${k}_c$c.txt
    tmux kill-window -t htr:draftsrv
  done
done
# the published draft at 8 drafted tokens, for the comparison (today's speed run had it at 16 only)
for c in 1 8 64; do
  serve $READER 8
  line=$(OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8013/v1 runs/htr/test_read_old_pipeline/images $D/runs/rl/reads_old_k8_c$c.jsonl $c /mnt/scratch/gabriel/htr/speed_1208/warm 2>>$D/runs/rl/bench.err | tail -n 1)
  echo "{\"reader\": \"published, vLLM, published draft, 8 drafted\", ${line#\{}" | tee -a $D/runs/rl/speed.jsonl
  tmux kill-window -t htr:draftsrv
done
log "finished"
