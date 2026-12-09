#!/bin/bash
# D9 step b: T3, c_experts, the fixed programs (ulysses vs o, the sandbox Spearman) on the DAG code
H=~/aksolve/ir-c-search/step3/scratch/header_d9.sh
O=~/aksolve/ir-c-search/step3/final/d9/b
F=~/aksolve/ir-c-search/step3/final/d6
P=~/aksolve/ir-c-search/step3/d8/space_C2_8_reprice.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
N=~/aksolve/ir-c-search/step3/source
mkdir -p $O
cd $N && $H $O/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
cd $N && $H $O/c_experts.log timeout 3000 $PY $X/c_experts.py $O/c_experts.json
cd $N && $H $O/fixed.log timeout 2400 $PY $X/d8_fixed.py $P $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/fixed.json
echo done > $O/DONE
