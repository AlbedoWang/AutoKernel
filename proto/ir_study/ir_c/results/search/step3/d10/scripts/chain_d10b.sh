#!/bin/bash
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10
F=~/aksolve/ir-c-search/step3/final/d6
P=~/aksolve/ir-c-search/step3/d10
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/2_price $P
cd ~/aksolve/ir-c-search/step3/source
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
step $O/2_price/price.log timeout 3000 $PY $X/d2_price.py $O/2_price/price.json $P/space_C2_8.pkl 16
step $O/2_price/build.log timeout 2400 $PY $X/d2_build.py $P/space_C2_8.pkl ~/aksolve/ir-c-search/step3/final/d9/c/b_baseline.json $O/2_price/build.json 120
step $O/2_price/tclass.log timeout 1800 $PY $X/d10_tclass.py $P/space_C2_8.pkl ~/aksolve/ir-c-search/step3/final/d9/c/nostart/diag/pool_programs.json $O/2_price/tclass.json
echo done > $O/2_price/DONE
