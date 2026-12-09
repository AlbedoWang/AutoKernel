#!/bin/bash
# D10 C5 step c (narrowing): the full C5 option space priced again on 16 processes with the exact pair count
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10/c5
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
cd ~/aksolve/ir-c-search/step3/source
$H $O/estimate/cover_pairs.log timeout 3600 $PY $X/d10_cover.py $O/estimate/cover_pairs.json C5 16
echo done > $O/DONE_F
