#!/bin/bash
# M2 runs: Stage 1 on C4 / C6 2x4 alone (timing), then flat 8 for both together; then the tests
H=~/aksolve/ir-c-search/step3/scratch/header_m2.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/1_stage1 $O/2_tests
cd ~/aksolve/ir-c-search/step3/source
for cs in C4 C6; do
  $H $O/1_stage1/stage1_${cs}_2x4.log timeout 3000 $PY $F/m2_stage1.py $O/1_stage1/stage1_${cs}_2x4.json 16 --case $cs --mesh 2x4
done
for cs in C4 C6; do
  $H $O/1_stage1/stage1_${cs}_8.log timeout 3000 $PY $F/m2_stage1.py $O/1_stage1/stage1_${cs}_8.json 16 --case $cs --mesh 8 &
done
wait
$H $O/2_tests/test_twostage.log timeout 3600 $PY -m pytest -q -p no:cacheprovider --durations=0 proto/ir_study/ir_c/test_twostage.py &
$H $O/2_tests/test_search.log timeout 3600 $PY -m pytest -q -p no:cacheprovider proto/ir_study/ir_c/test_search.py &
wait
echo done > $O/DONE
