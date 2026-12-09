#!/bin/bash
# 9 Dec (Gabriel: "please retrain the new Dflash2 ... look at specbench ... train and test and verify and than push"):
# the DFlash2 draft for the published (RL) reader, trained again on five times the pages. E94 (4,000 pages, warm
# from the published draft) gained nothing; data is the lever not yet pulled.
#   0. the VL describer on GPU 2 is stopped (it resumes from its file at the end)
#   1. the published reader (no draft) reads 16,000 more pages of pool_v3 (sets/more: other pages than E94's, no
#      volume of the val pages or of the test pages): its answers
#   2. their cache on /mnt/work (17.7 MB a page: 283 GB; /mnt/scratch is 96 % full), then one folder of links over
#      E94's 4,000 and these 16,000
#   3. two arms from the published draft, LR 3e-4 (E94's best), 3 epochs: a the loss decay 7 (the recipe's default),
#      b decay 14 (a drafted token at position 16 weighs 0.32 instead of 0.10: more weight on long acceptance)
#   4. the published draft and both arms on the val cache (measure.sh)
#   5. the sweep, as specbench sweeps (github.com/merveenoyan/specbench): no draft, then 4, 8, 16 and 32 drafted
#      tokens (32 = the block's 33 less the anchor, specbench's block_size - 1) for the published draft and the best
#      arm, each at 1 (per-page counters), 8 and 64 pages in flight on the 200 test pages, a fresh server a draft
#      length; then spec_report.py (CER, matched speed-up, sameness with no draft, loops, per-page acceptance)
#   tmux new -d -s gpu2 "bash runs/htr/draft/train_more.sh"    Log: /mnt/scratch/gabriel/htr/draft/more.log
cd /home/gabriel/Desktop/diffu2 || exit 1
D=/mnt/scratch/gabriel/htr/draft; N=$D/sets/more; W=/mnt/work/gabriel/htr/draft_cache; O=$D/runs/more
READER=/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader; OLD=$READER/dflash2/model.safetensors
T=$D/tables/published-rl; PY=packages/htr_train/envs/nemotron_parse/.venv/bin/python
mkdir -p $W $O
log() { echo "[$(date '+%F %T')] $*" | tee -a $D/more.log; }
serve() {  # serve DIR DRAFT: 0 when the server came up
  tmux kill-window -t htr:draftsrv 2>/dev/null; sleep 5
  tmux new-window -d -t htr -n draftsrv "GPU=2 PORT=8013 FRACTION=0.85 SEQS=128 DRAFT=$2 bash runs/htr/parse_serve.sh $1 2>&1 | tee $O/serve_$3.log"
  until curl -s -m 2 http://127.0.0.1:8013/v1/models > /dev/null 2>&1; do sleep 10; tmux list-windows -t htr -F '#W' | grep -q -x draftsrv || { log "FAILED server $3"; return 1; }; done
}
tmux has-session -t =htr 2>/dev/null || tmux new-session -d -s htr

if [ "${FROM:-0}" -le 0 ]; then
log "0. the VL describer stopped for the draft (resumes at the end)"
docker stop nemotron-vl > /dev/null 2>&1; sleep 20
fi

if [ "${FROM:-0}" -le 1 ]; then
log "1. answers of the published reader on $(wc -l < $N/train.jsonl) more pages"
serve $READER 0 answers || exit 1
mkdir -p $N/train.images
python3 -I -c "import json,os,sys; [os.path.lexists(f'{sys.argv[3]}/{json.loads(m)[\"id\"]}.jpg') or os.symlink(json.loads(r)['images'][0], f'{sys.argv[3]}/{json.loads(m)[\"id\"]}.jpg') for r, m in zip(open(sys.argv[1]).read().split(chr(10))[:-1], open(sys.argv[2]).read().split(chr(10))[:-1], strict=True)]" $N/train.jsonl $N/train.meta.jsonl $N/train.images
OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8013/v1 $N/train.images $N/train.reads.jsonl 128 2>&1 | tail -n 1 | tee -a $D/more.log
python3 -I -c "import json,sys; rows=[json.loads(l) for l in open(sys.argv[1]).read().split(chr(10)) if l]; open(sys.argv[2],'w').write(''.join(json.dumps({'id': r['id'], 'raw': r['raw'].replace('</s>','').replace('<s>','').replace('<pad>',''), 'finish': r['finish']}, ensure_ascii=False)+chr(10) for r in rows))" $N/train.reads.jsonl $N/train.answers.jsonl
log "answers: $(wc -l < $N/train.answers.jsonl)"
[ "$(wc -l < $N/train.answers.jsonl)" -ge $(( $(wc -l < $N/train.jsonl) * 9 / 10 )) ] || { log "FAILED: too few answers"; exit 1; }
tmux kill-window -t htr:draftsrv; sleep 10
fi

if [ "${FROM:-0}" -le 2 ]; then
log "2. the cache of the 16,000 pages, 4 shards side by side"
for start in 0 4000 8000 12000; do
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 $PY runs/htr/draft/make_cache.py --reader $READER --out $W/more16000 --tables $T \
    --pages $N/train.jsonl --answers $N/train.answers.jsonl --start $start --limit 4000 > $D/cache_more_$start.log 2>&1 &
  [ $start = 0 ] && sleep 120
done
wait
n=$(ls $W/more16000 | grep -c '\.ckpt$'); log "cache: $n of 16000 pages"
[ "$n" -ge 14400 ] || { log "FAILED: the cache is short"; exit 1; }
# one folder over both caches: links named a_ (E94's 4,000) and b_ (these), the manifest's count set to the sum
mkdir -p $W/train20000
python3 -I - $D/cache/rl_train4000 $W/more16000 $W/train20000 <<'E'
import json, os, sys
from pathlib import Path
old, new, out = (Path(p) for p in sys.argv[1:4])
count = 0
for tag, src in (("a", old), ("b", new)):
    for path in sorted(src.glob("*.ckpt")):
        link = out / f"{tag}_{path.name}"
        if not link.exists():
            os.symlink(path, link)
        count += 1
manifest = json.loads((new / "manifest.json").read_text())
manifest["num_samples"] = count
manifest["sources"] = [str(old), str(new)]
(out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
print(count)
E
log "train folder: $(ls $W/train20000 | grep -c '\.ckpt$') pages"
fi

if [ "${FROM:-0}" -le 3 ]; then
log "3. training, two arms (decay 7 and 14)"
for arm in "a 7" "b 14"; do
  set -- $arm; A=$D/runs/more_$1
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 /mnt/scratch/gabriel/envs/automodel/bin/python runs/htr/draft/train_draft.py -c runs/htr/draft/dflash2_parse.yaml --export $A/dflash2 \
    --recipe_args.target_model_name_or_path $T --recipe_args.init_draft_path $OLD --recipe_args.train_cache_path $W/train20000 --recipe_args.val_cache_path $D/cache/rl_val200 \
    --recipe_args.output_dir $A --checkpoint.checkpoint_dir $A/checkpoints --recipe_args.save_checkpoint_every_epoch true \
    --recipe_args.num_epochs 3 --optimizer.lr 3e-4 --recipe_args.loss_decay_gamma $2 --recipe_args.num_anchors 64 --recipe_args.log_every_steps 500 > $A.log 2>&1 &
  sleep 60
done
wait
for arm in a b; do [ -s $D/runs/more_$arm/dflash2/model.safetensors ] || { log "FAILED: arm $arm made no draft"; exit 1; }; log "arm $arm: $(grep -a -o 'Finished epoch [0-9]/3.\{0,120\}' $D/runs/more_$arm.log | tr '\n' ';')"; done
fi

if [ "${FROM:-0}" -le 4 ]; then
log "4. acceptance on the val cache"
for X in $OLD $D/runs/more_a/dflash2/model.safetensors $D/runs/more_b/dflash2/model.safetensors; do
  TARGET=$T bash runs/htr/draft/measure.sh $X $D/cache/rl_val200 2>&1 | tee -a $O/measure.log | grep -E 'SERVING' | cut -c1-200
done
log "measured"
fi

log "5. the sweep"
best=$(for arm in a b; do grep -a -o 'val_accept_len=[0-9.]*' $D/runs/more_$arm.log | tail -n 1 | sed "s/.*=/$arm /"; done | sort -k2 -n -r | head -n 1 | cut -d' ' -f1)
log "best arm by val_accept_len: $best"
R=$O/reader_new; mkdir -p $R/dflash2
for f in $READER/*; do [ "$(basename $f)" = dflash2 ] || ln -sfn $f $R/; done
cp $D/runs/more_$best/dflash2/* $R/dflash2/
echo "$best" > $O/best_arm
bench() {  # bench NAME K
  for c in 1 8 64; do
    line=$(SPEC_PER_PAGE=1 OMP_NUM_THREADS=1 uv run --with httpx python runs/htr/hub/speed_bench.py http://127.0.0.1:8013/v1 runs/htr/test_read_old_pipeline/images $O/reads_$1_k$2_c$c.jsonl $c /mnt/scratch/gabriel/htr/speed_1208/warm 2>>$O/bench.err | tail -n 1)
    echo "{\"draft\": \"$1\", \"k\": $2, ${line#\{}" | tee -a $O/speed.jsonl
    curl -s http://127.0.0.1:8013/metrics | grep -E '^vllm:spec_decode' > $O/spec_$1_k$2_c$c.txt
  done
  grep -a -i -E 'model loading took|weights took|KV cache' $O/serve_$1_k$2.log | tail -n 4 > $O/memory_$1_k$2.txt
}
serve $READER 0 none_k0 && bench none 0
for k in 4 8 16 32; do
  serve $READER $k published_k$k && bench published $k
  serve $R $k new_k$k && bench new $k
done
tmux kill-window -t htr:draftsrv 2>/dev/null
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --with rapidfuzz python runs/htr/draft/spec_report.py $O 2>&1 | tail -n 30 >> $D/more.log
log "finished"
log "the VL describer started again"
tmux has-session -t =gpu2vl 2>/dev/null || tmux new-session -d -s gpu2vl "bash runs/htr/curate/vl_describe_rest.sh"
