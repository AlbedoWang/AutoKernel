#!/bin/bash
# D16 step 4: the C5 run with the 23 starts (TimeLimit 1800), the merged re-rank, the plans, the absorbed-form summary
H=~/aksolve/ir-c-search/step3/scratch/header_d16.sh
O=~/aksolve/ir-c-search/step3/final/d16
P=~/aksolve/ir-c-search/step3/d16
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/3_run/starts $O/3_run/plans
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
cd ~/aksolve/ir-c-search/step3/source
step $O/3_run/starts/d4_solve.log timeout 5400 $PY $X/d4_solve.py $P/space_C5_8.pkl $O/2_build/build.json $O/3_run/starts 1800 C5
step $O/3_run/plans/d6_plans.log timeout 3600 $PY $X/d6_plans.py $O/3_run/plans $O/1_price/b_baseline.json - $O/3_run/starts/C5_8_factored.json
step $O/3_run/summary.log timeout 600 $PY $X/d16_summary.py $O/3_run/starts/C5_8_factored.json proto/ir_study/h100_anchor/proposal_mla/forms.log
echo done > $O/DONE_B
