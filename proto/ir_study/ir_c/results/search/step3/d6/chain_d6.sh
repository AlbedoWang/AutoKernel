#!/bin/bash
# D6 part 2: the full C2 flat 8 space priced (16 processes), built with the expert starts, solved with and without them
# (one after the other), then the plans to time (pro6000); stops at the first step that does not exit 0
H=~/aksolve/ir-c-search/step3/scratch/header_d6.sh
O=~/aksolve/ir-c-search/step3/final/d6
P=~/aksolve/ir-c-search/step3/d6
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
A=proto/ir_study/ir_c/results/search/h100_anchor/plans
mkdir -p $P $O/starts $O/nostart $O/plans
cd ~/aksolve/ir-c-search/step3/source
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
step $O/price.log timeout 3000 $PY $X/d2_price.py $O/price.json $P/space_C2_8.pkl 16
step $O/build.log timeout 2400 $PY $X/d2_build.py $P/space_C2_8.pkl $O/b_baseline.json $O/build.json 120
step $O/starts/d4_solve.log timeout 3000 $PY $X/d4_solve.py $P/space_C2_8.pkl $O/build.json $O/starts 600
step $O/nostart/d4_solve.log timeout 3000 $PY $X/d4_solve.py $P/space_C2_8.pkl none $O/nostart 600
step $O/plans/d6_plans.log timeout 1800 $PY $X/d6_plans.py $O/plans $O/b_baseline.json $A/d_ulysses.json $O/starts/C2_8_factored.json $O/nostart/C2_8_factored.json
echo done > $O/DONE
