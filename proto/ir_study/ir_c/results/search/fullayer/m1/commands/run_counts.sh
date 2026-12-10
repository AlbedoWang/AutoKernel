#!/bin/bash
H=~/aksolve/ir-c-search/step3/scratch/header_m1.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m1/1_counts
PY="/home/kaijian/ak_solve_env/bin/python -P"
cd ~/aksolve/ir-c-search/step3/source
for cs in C4 C6; do for ms in 8 2x4 4x2; do
  $H $O/counts_${cs}_${ms}.log timeout 3600 $PY proto/ir_study/ir_c/results/search/fullayer/m1_counts.py $O/space_HEAD_385dc5b.py $O/counts_${cs}_${ms}.json --case $cs --mesh $ms &
done; done
wait
echo done > $O/DONE
