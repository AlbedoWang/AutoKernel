#!/bin/bash
# M2d: Stage 1 alone (time_limit_per_solve 29.5 passed explicitly) on the four configs in sequence, from the clean 360c322
# snapshot; then the per-G' MacroOp counts of C4 / C6 (M1)
H=~/aksolve/ir-c-search/m2d_header.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2d
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=~/aksolve/ir-c-search/m2d_scripts
cd ~/aksolve/ir-c-search/m2d_src_360c322
mkdir -p $O/1_stage1 $O/2_gprime
for t in "C6 2x4" "C4 2x4" "C4 8" "C6 8"; do set -- $t
  $H $O/1_stage1/stage1_$1_$2.log timeout 3000 $PY $X/m2d_stage1.py $O/1_stage1/stage1_$1_$2.json 16 29.5 --case $1 --mesh $2
done
$H $O/2_gprime/gprime_C4.log timeout 1800 $PY $X/m2d_gprime.py $O/2_gprime/gprime_C4.json 16 --case C4
$H $O/2_gprime/gprime_C6.log timeout 1800 $PY $X/m2d_gprime.py $O/2_gprime/gprime_C6.json 28 --case C6
echo done > $O/DONE
