#!/bin/bash
# FINAL M3: run_twostage.py on the four configs, in sequence, from the clean f0ca5d0 snapshot (Stage 1 live, budget 240 s,
# 16 processes, seed 0)
H=~/aksolve/ir-c-search/m3_final_header.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m3_final
PY="/home/kaijian/ak_solve_env/bin/python -P"
cd ~/aksolve/ir-c-search/m3_final_src_f0ca5d0
mkdir -p $O
for t in "C4 2x4" "C4 8" "C6 2x4" "C6 8"; do set -- $t
  mkdir -p $O/$1_$2
  $H $O/$1_$2/run_twostage_$1_$2.log timeout 3000 $PY proto/ir_study/ir_c/results/search/twostage/run_twostage.py $O/$1_$2 --case $1 --mesh $2 --budget 240 --procs 16 --seed 0
done
echo done > $O/DONE_RUNS
