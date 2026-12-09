#!/bin/bash
# D11 C5: build from the D10 pickle (no re-pricing) and map the 23 experts as MIP starts
H=~/aksolve/ir-c-search/step3/scratch/header_d11.sh
O=~/aksolve/ir-c-search/step3/final/d11/c5
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O
cd ~/aksolve/ir-c-search/step3/source
$H $O/build.log timeout 7200 $PY $X/d2_build.py $P5 ~/aksolve/ir-c-search/step3/final/d10/c5/b_baseline.json $O/build.json 120 C5
echo done > $O/DONE_BUILD
