#!/bin/bash
# M5 (FA3 table): run_twostage.py with M3 final's settings (fullayer/m3_final/commands/run_m3f.sh: Stage 1 live, budget
# 240 s, 16 processes, seed 0, timeout 3000) on C4 2x4 and C6 2x4, in sequence, from ~/aksolve/ir-c-search/
# m5_fa3_run_6bb7fc2 (clean 6bb7fc2 snapshot; only the four M0c 2x4 files replaced by the rerun under this table,
# REPLACED_M0C.txt), plus --emit-fused (exports only: the unfused and fused plan records of every row)
H=~/aksolve/ir-c-search/step3/final/fullayer/m5_fa3/commands/header_m5.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m5_fa3
PY="/home/kaijian/ak_solve_env/bin/python -P"
cd ~/aksolve/ir-c-search/m5_fa3_run_6bb7fc2
mkdir -p $O
for t in "C4 2x4" "C6 2x4"; do set -- $t
  mkdir -p $O/$1_$2
  bash $H $O/$1_$2/run_twostage_$1_$2.log timeout 3000 $PY proto/ir_study/ir_c/results/search/twostage/run_twostage.py $O/$1_$2 --case $1 --mesh $2 --budget 240 --procs 16 --seed 0 --emit-fused
done
echo done > $O/DONE_RUNS
