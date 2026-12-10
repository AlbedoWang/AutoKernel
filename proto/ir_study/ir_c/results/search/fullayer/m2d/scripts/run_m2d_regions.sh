#!/bin/bash
# M2d part 3, second presentation: the per-G' MacroOp counts of C4 / C6 with the region factorization (m2d_gprime.py
# rewritten; the first version's outputs stay in 2_gprime/, its script in m2d_scripts_v1/)
H=~/aksolve/ir-c-search/m2d_header.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2d
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=~/aksolve/ir-c-search/m2d_scripts
cd ~/aksolve/ir-c-search/m2d_src_360c322
mkdir -p $O/3_gprime_regions
$H $O/3_gprime_regions/gprime_C4.log timeout 1800 $PY $X/m2d_gprime.py $O/3_gprime_regions/gprime_C4.json 16 --case C4
$H $O/3_gprime_regions/gprime_C6.log timeout 1800 $PY $X/m2d_gprime.py $O/3_gprime_regions/gprime_C6.json 28 --case C6
