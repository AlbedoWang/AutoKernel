#!/bin/bash
# D9 step a, refined: (1) with the one-sided compute split; the row check with gates read at the program's values and
# fused launches apart; old (aa7ebb4) and new; the new model's size
H=~/aksolve/ir-c-search/step3/scratch/header_d9.sh
O=~/aksolve/ir-c-search/step3/final/d9/rows2
F=~/aksolve/ir-c-search/step3/final/d6
P=~/aksolve/ir-c-search/step3/d8/space_C2_8_reprice.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
B=~/aksolve/ir-c-search/step3/base_aa7ebb4
N=~/aksolve/ir-c-search/step3/source
mkdir -p $O
cd $N && $H $O/rows_new.log timeout 3600 $PY $X/d9_rows.py $O/rows_new.json $P $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json
cd $B && $H $O/rows_old.log timeout 3600 $PY $X/d9_rows.py $O/rows_old.json $P $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json
cd $N && $H $O/build.log timeout 2400 $PY $X/d2_build.py $P $F/b_baseline.json $O/build.json 120
echo done > $O/DONE
