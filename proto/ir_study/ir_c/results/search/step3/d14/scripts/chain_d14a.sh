#!/bin/bash
# D14: the diagnosis of o against ulysses on C5, the merged re-rank, T3 for the milp.assemble refactor
H=~/aksolve/ir-c-search/step3/scratch/header_d14.sh
O=~/aksolve/ir-c-search/step3/final/d14
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
R=~/aksolve/ir-c-search/step3/final/d13
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/1_diag $O/2_merge $O/3_t3
cd ~/aksolve/ir-c-search/step3/source
$H $O/1_diag/diag.log timeout 5400 $PY $X/d14_diag.py $P5 $R/5_run/starts/C5_8_factored.json $O/1_diag
$H $O/2_merge/merge.log timeout 1800 $PY $X/d14_merge.py $R/5_run/starts/C5_8_factored.json $R/3_c5/build.json $P5 $O/2_merge/merge.json
$H $O/3_t3/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
echo done > $O/DONE_A
