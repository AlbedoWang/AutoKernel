#!/bin/bash
# M0: the lowerable experts per case x mesh; $1 = before | after (before: the pre-fix snapshot of the source)
H=~/aksolve/ir-c-search/step3/scratch/header_m0.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m0_gate/3_lowerable/$1
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O
if [ "$1" = before ]; then cd ~/aksolve/ir-c-search/m0_before_src; else cd ~/aksolve/ir-c-search/step3/source; fi
for cs in C4 C6; do for ms in 8 2x4 4x2; do
  $H $O/${cs}_${ms}.log timeout 3600 $PY $F/m0_lowerable.py $O/${cs}_${ms}.json --case $cs --mesh $ms &
done; done
wait
echo done > $O/DONE
