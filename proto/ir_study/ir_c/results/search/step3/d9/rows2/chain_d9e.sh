#!/bin/bash
# D9 step c, part 1: the experts' S1 on the current code and the sampled estimate
H=~/aksolve/ir-c-search/step3/scratch/header_d9.sh
O=~/aksolve/ir-c-search/step3/final/d9/c
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
N=~/aksolve/ir-c-search/step3/source
mkdir -p $O/estimate
cd $N && $H $O/b_baseline.log timeout 1800 $PY $X/b_baseline.py $O/b_baseline.json ../out/cp3b_cp2_fused_C2_8.json 8
cd $N && $H $O/estimate/d_estimate.log timeout 3600 $PY $X/d_estimate.py $O/estimate/d_estimate.json 0.02 0 60
cd $N && $H $O/estimate/d2_identity.log timeout 1800 $PY $X/d2_identity.py 16
echo done > $O/DONE_E
