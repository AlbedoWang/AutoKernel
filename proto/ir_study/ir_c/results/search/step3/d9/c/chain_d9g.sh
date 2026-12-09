#!/bin/bash
# D9 step c, part 3: the no-start run again after lower.py's fused-slot check raises C9 Illegal (it crashed with a
# TypeError on pool 12, d9_lower_diag.py), then the plans to time; stops at the first step that does not exit 0
H=~/aksolve/ir-c-search/step3/scratch/header_d9.sh
O=~/aksolve/ir-c-search/step3/final/d9/c
P=~/aksolve/ir-c-search/step3/d9
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
A=proto/ir_study/ir_c/results/search/h100_anchor/plans
mkdir -p $O/nostart2 $O/plans
cd ~/aksolve/ir-c-search/step3/source
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED2; exit 1; }; }
step $O/nostart2/d4_solve.log timeout 3000 $PY $X/d4_solve.py $P/space_C2_8.pkl none $O/nostart2 600
step $O/plans/d6_plans.log timeout 1800 $PY $X/d6_plans.py $O/plans $O/b_baseline.json $A/d_ulysses.json $O/starts/C2_8_factored.json $O/nostart2/C2_8_factored.json
echo done > $O/DONE_G
