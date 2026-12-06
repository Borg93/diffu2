#!/bin/bash
# 3 Dec: the pool pages the server's repetition stop cut short since 26 Nov, read again on the CPU with the guarded
# reader (runs/htr/curate/prototypes/reread_cpu.py, as on 25 Nov for trusted_v1, pool_v2 and the first of
# pool_v3, with the same command and those three pools): pool_v3's last 889, pool_v4's 4,551 and pool_v5's as its
# read goes on (812 on 3 Dec 08:05); three shards
# of 8 threads at low priority, about 2.7 pages a minute a shard; resumable (ids written are skipped), so run it again
# when pool_v5 is read. Then `page_columns_to_lance.py rereads` joins them (runs/htr/curate/columns_refresh.sh does not).
#   tmux new -d -s reread "bash runs/htr/reread_cpu2.sh"        Logs: runs/htr/curate/pool_read/reread_cpu2.shardK.log
cd /home/gabriel/Desktop/diffu2 || exit 1
PY=packages/htr_train/envs/nemotron_parse/.venv/bin/python
for k in 0 1 2; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 15 $PY runs/htr/curate/prototypes/reread_cpu.py $k 3 8 pool_v3 pool_v4 pool_v5 > runs/htr/curate/pool_read/reread_cpu2.shard$k.log 2>&1 &
done
wait
echo "[$(date '+%F %T')] done" >> runs/htr/curate/pool_read/reread_cpu2.shard0.log
