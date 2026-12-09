#!/bin/bash
# D14: the counterfactuals on o's fixed program (diagnostics only)
H=~/aksolve/ir-c-search/step3/scratch/header_d14.sh
O=~/aksolve/ir-c-search/step3/final/d14
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
R=~/aksolve/ir-c-search/step3/final/d13
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/5_cf
cd ~/aksolve/ir-c-search/step3/source
$H $O/5_cf/cf.log timeout 5400 $PY $X/d14_cf.py $P5 $R/5_run/starts/C5_8_factored.json $O/1_diag/timeline_o.csv $O/5_cf/cf.json
echo done > $O/DONE_C
