#!/bin/bash
# the realization task: T3 and c_experts again after the copy_src engine fix (pro6000)
H=~/aksolve/ir-c-search/step3/scratch/header_r.sh
O=~/aksolve/ir-c-search/step3/final/realization
PY="/home/kaijian/ak_solve_env/bin/python -P"
cd ~/aksolve/ir-c-search/step3/source
$H $O/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
$H $O/c_experts.log timeout 3000 $PY proto/ir_study/ir_c/results/search/step3/c_experts.py $O/c_experts.json
echo done > $O/DONE2
