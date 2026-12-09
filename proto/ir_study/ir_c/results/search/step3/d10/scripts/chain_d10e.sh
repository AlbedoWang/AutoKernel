#!/bin/bash
# D10 C5 step c: the sampled estimate (2% sample, one process; procs 1 vs 16 on the same sample)
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10/c5
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/estimate
cd ~/aksolve/ir-c-search/step3/source
$H $O/estimate/d_estimate.log timeout 5400 $PY $X/d_estimate.py $O/estimate/d_estimate.json 0.02 0 60 C5
$H $O/estimate/d2_identity.log timeout 5400 $PY $X/d2_identity.py 16 C5
echo done > $O/DONE_E
