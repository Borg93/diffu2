#!/bin/bash
# CURATION E99 (11 Dec): does Ray Data feed a server as well as the benchmark's own client? Behind after_soak7.sh on
# GPU 0. One server setting (vLLM main, registered attention class, compiled encoder, draft 16, graphs sized for the
# load), 2,000 pool pages, 128 in flight, a fresh server each, two rounds in turn:
#   tp    speed_bench.py (asyncio, one process)
#   ray   ray_read.py (Ray Data, one actor holding the 128 slots)
#   bash runs/htr/hub/after_soak8.sh      Results: /mnt/scratch/gabriel/htr/after_soak8/summary.txt
cd /home/gabriel/Desktop/diffu2 || exit 1
S=/mnt/scratch/gabriel/htr; O=$S/after_soak8; mkdir -p $O; M=/mnt/scratch/gabriel/envs/vllm_main
run() {  # run NAME CLIENT
  env GPU=0 RULES=norepeat DRAFTS=16 CONCS=128 PAGES=$S/soak_pages_2000 COMPILE_ENC=1 ENC_FA4=4 VENV=$M FA4_CODE= ENVX="CG=seqs" CLIENT=$2 READER=$S/hub_stage_1211/reader_fastproc OUT=$O/$1 bash runs/htr/hub/speed_norepeat.sh > $O/$1.run.log 2>&1
  code=$?
  echo "$1: exit $code faults $(cat $O/$1/serve_*.log 2>/dev/null | grep -c illegal) $(tail -n 1 $O/$1/results.jsonl 2>/dev/null | cut -c1-330) $(tail -n 2 $O/$1/bench.err 2>/dev/null | tr '\n' ' ' | cut -c1-200)" | tee -a $O/summary.txt
  [ $code = 3 ] && exit 3
}
for r in 1 2; do
  run tp_$r speed_bench
  run ray_$r ray_read
done
echo "after_soak8 finished $(date '+%F %T')" | tee -a $O/summary.txt
