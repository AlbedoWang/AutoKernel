#!/bin/bash
# D13 item 1: the required ops (rule vs brute force, C2 and C5), the residents report
H=~/aksolve/ir-c-search/step3/scratch/header_d13.sh
O=~/aksolve/ir-c-search/step3/final/d13/1_required
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O
cd ~/aksolve/ir-c-search/step3/source
$H $O/required.log timeout 1800 $PY $X/d13_required.py $O/required.json 1e4 C2 C5
$H $O/residents.log timeout 600 $PY $X/d12_residents.py $O/residents.json C2 C5
echo done > $O/DONE
