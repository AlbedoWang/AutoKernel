#!/bin/bash
# M0 part 2 on the current leaf_tables.jsonl: the GEMM / S1 probe of every expert at its own placement on C4 and C6
# 2x4; the sampled cost of b_baseline's exhaustive 1/N enumeration; the small-instance check of the rewritten
# full-layer programs on C4 / C6 x the three meshes
H=~/aksolve/ir-c-search/step3/scratch/header_m0.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m0_gate
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/2_probe $O/5_check
cd ~/aksolve/ir-c-search/step3/source
for cs in C4 C6; do
  $H $O/2_probe/gemm_own_${cs}_2x4.log timeout 3600 $PY $F/m0_gemm.py - $O/2_probe/gemm_own_${cs}_2x4.json --case $cs --mesh 2x4 &
  $H $O/2_probe/sample_${cs}_2x4.log timeout 3600 $PY $O/2_probe/m0_sample.py $cs 2x4 4 5 &
  for ms in 8 2x4 4x2; do
    $H $O/5_check/${cs}_${ms}.log timeout 3600 $PY $F/m0_check.py $O/5_check/${cs}_${ms}.json --case $cs --mesh $ms &
  done
done
wait
echo done > $O/2_probe/DONE
