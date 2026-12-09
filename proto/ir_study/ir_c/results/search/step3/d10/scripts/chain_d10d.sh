#!/bin/bash
# D10 check 4: the C2 flat 8 search with and without the 25 starts, then the plans; stops at the first failure
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10/4_search
P=~/aksolve/ir-c-search/step3/d10/space_C2_8.pkl
B=~/aksolve/ir-c-search/step3/final/d10/2_price/build.json
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
A=proto/ir_study/ir_c/results/search/h100_anchor/plans
mkdir -p $O/starts $O/nostart $O/plans
cd ~/aksolve/ir-c-search/step3/source
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
step $O/starts/d4_solve.log timeout 3000 $PY $X/d4_solve.py $P $B $O/starts 600
step $O/nostart/d4_solve.log timeout 3000 $PY $X/d4_solve.py $P none $O/nostart 600
step $O/plans/d6_plans.log timeout 1800 $PY $X/d6_plans.py $O/plans ~/aksolve/ir-c-search/step3/final/d9/c/b_baseline.json $A/d_ulysses.json $O/starts/C2_8_factored.json $O/nostart/C2_8_factored.json
echo done > $O/DONE
