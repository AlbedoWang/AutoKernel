#!/bin/bash
# D10 checks 1-2: (3') against the 66 S1 schedules (rows2 method; the D8 re-priced pickle), then fresh C2 pricing with
# the finer time class, build and the 25 starts, and the time-class regression on pool 12; stop at the first failure
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10
F=~/aksolve/ir-c-search/step3/final/d6
P8=~/aksolve/ir-c-search/step3/d8/space_C2_8_reprice.pkl
P=~/aksolve/ir-c-search/step3/d10
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/1_rows $O/2_price $P
cd ~/aksolve/ir-c-search/step3/source
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
step $O/1_rows/rows.log timeout 3600 $PY $X/d9_rows.py $O/1_rows/rows.json $P8 $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json
echo done > $O/1_rows/DONE
