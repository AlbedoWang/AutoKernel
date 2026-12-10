#!/bin/bash
# D16 steps 2-3: the C5 experts' S1 with the fa3_qv rows, the fresh C5 pricing, the fa3_qv count, the build + 23 starts
H=~/aksolve/ir-c-search/step3/scratch/header_d16.sh
O=~/aksolve/ir-c-search/step3/final/d16
P=~/aksolve/ir-c-search/step3/d16
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/1_price $O/2_build $P
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
cd ~/aksolve/ir-c-search/step3/source
step $O/1_price/b_baseline.log timeout 1800 $PY $X/b_baseline.py $O/1_price/b_baseline.json - 8 C5
step $O/1_price/price.log timeout 7200 $PY $X/d2_price.py $O/1_price/price.json $P/space_C5_8.pkl 16 C5
step $O/1_price/impls.log timeout 3600 $PY $X/d16_impls.py $P/space_C5_8.pkl C5 $O/1_price/impls.json
step $O/2_build/build.log timeout 7200 $PY $X/d2_build.py $P/space_C5_8.pkl $O/1_price/b_baseline.json $O/2_build/build.json 120 C5
step $O/2_build/gate.log timeout 300 $PY $X/d15_gate.py build $O/2_build/build.json
echo done > $O/DONE_A
