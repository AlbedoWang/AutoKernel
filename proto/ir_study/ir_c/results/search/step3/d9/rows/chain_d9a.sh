#!/bin/bash
# D9 step a: the order rows against S1 schedules, old (HEAD aa7ebb4) and new (DAG rows); the D8 model's size for reference
H=~/aksolve/ir-c-search/step3/scratch/header_d9.sh
O=~/aksolve/ir-c-search/step3/final/d9
F=~/aksolve/ir-c-search/step3/final/d6
P=~/aksolve/ir-c-search/step3/d8/space_C2_8_reprice.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
B=~/aksolve/ir-c-search/step3/base_aa7ebb4
N=~/aksolve/ir-c-search/step3/source
mkdir -p $O/rows $O/build
cd $B && $H $O/rows/rows_old.log timeout 3600 $PY $X/d9_rows.py $O/rows/rows_old.json $P $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json
cd $N && $H $O/rows/rows_new.log timeout 3600 $PY $X/d9_rows.py $O/rows/rows_new.json $P $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json
cd $B && $H $O/build/build_d8.log timeout 2400 $PY $X/d2_build.py $P $F/b_baseline.json $O/build/build_d8.json 120
echo done > $O/DONE_A
