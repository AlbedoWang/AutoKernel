#!/bin/bash
# D10 check 3 (step b): T3, c_experts, ulysses vs o and the sandbox Spearman, the effect of (3'); on the new pickle
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10
F=~/aksolve/ir-c-search/step3/final/d6
P=~/aksolve/ir-c-search/step3/d10/space_C2_8.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/3_b
cd ~/aksolve/ir-c-search/step3/source
$H $O/3_b/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
$H $O/3_b/c_experts.log timeout 3000 $PY $X/c_experts.py $O/3_b/c_experts.json
$H $O/3_b/fixed.log timeout 2400 $PY $X/d8_fixed.py $P $O/2_price/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/3_b/fixed.json
$H $O/3_b/dags.log timeout 2400 $PY $X/d10_dags.py $P $O/2_price/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/3_b/dags.json
echo done > $O/3_b/DONE
