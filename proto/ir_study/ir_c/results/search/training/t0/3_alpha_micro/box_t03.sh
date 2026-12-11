#!/bin/bash
# T0.3, one batch on the 8xH100 box from ~/ak_t0 (run_t0.sh, under nohup flock ~/.gpu.lock), NVLS on (NCCL defaults
# plus execute.py's two settings; NCCL_NVLS_ENABLE never set):
#   0 the NVLS gate (training/t0/nvls_gate.sh); unhealthy -> stop
#   1 nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu --format=csv -lms 200 in the
#     background -> clocks.csv, for the whole timing
#   2 smoke: bench_alpha.py --quick (2 GEMM shapes x 2 collective configs) -> smoke.jsonl; an error -> stop
#   3 bench_alpha.py, every shape x config -> alpha_table.jsonl
#   4 stop the clock logger; summarize_alpha.py -> summary.log
# usage (box): bash box_t03.sh OUT_DIR
set -u
O=$1; mkdir -p $O
T=proto/ir_study/ir_c/results/search/training/t0
S=$T/3_alpha_micro
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
finish() { [ -n "${SMI:-}" ] && kill $SMI 2>/dev/null; date -u +BATCH_END_%FT%TZ >> $O/lock.txt; date -u +%FT%TZ > $O/DONE; exit $1; }
bash $T/nvls_gate.sh $O || { echo "NVLS unhealthy: stopped" >> $O/lock.txt; finish 1; }
nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu --format=csv -lms 200 > $O/clocks.csv 2>&1 &
SMI=$!
nvidia-smi -q -d CLOCK,POWER,PERFORMANCE > $O/nvidia_smi_q.txt 2>&1
proto/ir_study/h100_anchor/run.sh $O/smoke.log timeout 1200 torchrun --nproc_per_node=8 $S/bench_alpha.py $O/smoke.jsonl \
  --quick > /dev/null
echo "exit: $?" >> $O/smoke.log
if ! grep -q "^done: errors 0" $O/smoke.log; then echo "smoke failed: stopped" >> $O/lock.txt; finish 1; fi
proto/ir_study/h100_anchor/run.sh $O/bench_alpha.log timeout 5400 torchrun --nproc_per_node=8 $S/bench_alpha.py \
  $O/alpha_table.jsonl > /dev/null
echo "exit: $?" >> $O/bench_alpha.log
kill $SMI 2>/dev/null; SMI=
python3 $S/summarize_alpha.py $O > $O/summarize.log 2>&1; echo "exit: $?" >> $O/summarize.log
finish 0
