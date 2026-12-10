#!/bin/bash
# M0b step 3a: sampled cost of the coordinate-descent baseline: 3 programs per case on 2x4, 2 on flat 8
H=~/aksolve/ir-c-search/step3/scratch/header_m0b.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m0b_baseline/1_sample
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O
cd ~/aksolve/ir-c-search/step3/source
for cs in C4 C6; do
  $H $O/sample_${cs}_2x4.log timeout 3600 $PY $F/m0b_sample.py 3 --case $cs --mesh 2x4 &
  $H $O/sample_${cs}_8.log timeout 3600 $PY $F/m0b_sample.py 2 --case $cs --mesh 8 &
done
wait
echo done > $O/DONE
