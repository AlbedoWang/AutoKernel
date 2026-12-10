#!/bin/bash
# M2c step 4: the Stage 1 sweep with the reductions (m2b_stage1.py: solve_pareto_skeletons' defaults) on the four
# case x mesh, one after another (timing); then test_twostage
H=~/aksolve/ir-c-search/step3/scratch/header_m2c.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2c
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/4_stage1 $O/5_tests
cd ~/aksolve/ir-c-search/step3/source

for t in "C6 2x4" "C4 2x4" "C4 8" "C6 8"; do set -- $t
  $H $O/4_stage1/stage1_$1_$2.log timeout 3000 $PY $F/m2b_stage1.py $O/4_stage1/stage1_$1_$2.json 16 --case $1 --mesh $2
done
$H $O/5_tests/test_twostage.log timeout 3600 $PY -m pytest -q -p no:cacheprovider --durations=0 proto/ir_study/ir_c/test_twostage.py
echo done > $O/DONE_4
