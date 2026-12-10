#!/bin/bash
# M2b runs, one after another (timing): Stage 1 on C4 / C6 x 2x4 / 8; the Ulysses diagnostic on C4 2x4; test_twostage
H=~/aksolve/ir-c-search/step3/scratch/header_m2b.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2b
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/1_stage1 $O/2_ulysses $O/3_tests
cd ~/aksolve/ir-c-search/step3/source
for t in "C4 2x4" "C6 2x4" "C4 8" "C6 8"; do
  set -- $t
  $H $O/1_stage1/stage1_$1_$2.log timeout 3000 $PY $F/m2b_stage1.py $O/1_stage1/stage1_$1_$2.json 16 --case $1 --mesh $2
done
$H $O/2_ulysses/ulysses_C4_2x4.log timeout 3000 $PY $F/m2b_ulysses.py $O/2_ulysses/ulysses_C4_2x4.json "ulysses|sp" 16 --case C4 --mesh 2x4
$H $O/3_tests/test_twostage.log timeout 3600 $PY -m pytest -q -p no:cacheprovider --durations=0 proto/ir_study/ir_c/test_twostage.py
echo done > $O/DONE
