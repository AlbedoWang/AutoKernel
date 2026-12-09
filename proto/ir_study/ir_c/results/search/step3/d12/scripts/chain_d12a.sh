#!/bin/bash
# D12 checks 1-2: the optional sets of C2 (with the model built with the old and the new set) and C5
H=~/aksolve/ir-c-search/step3/scratch/header_d12.sh
O=~/aksolve/ir-c-search/step3/final/d12/1_optional
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O
cd ~/aksolve/ir-c-search/step3/source
$H $O/C2.log timeout 1800 $PY $X/d12_optional.py $O/C2.json ~/aksolve/ir-c-search/step3/d10/space_C2_8.pkl C2 1
$H $O/C5.log timeout 600 $PY $X/d12_optional.py $O/C5.json ~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl C5 0
echo done > $O/DONE
