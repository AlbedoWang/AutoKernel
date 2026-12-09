#!/bin/bash
# D10 C5 steps a-b: the experts' S1 on the calibrated S1, and the attention coverage of the full C5 option space
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10/c5
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O
cd ~/aksolve/ir-c-search/step3/source
$H $O/b_baseline.log timeout 3600 $PY $X/b_baseline.py $O/b_baseline.json - 8 C5
$H $O/cover.log timeout 5400 $PY $X/d10_cover.py $O/cover.json C5 16
echo done > $O/DONE_AB
