#!/bin/bash
# D10 C5 step d: pricing, build + the expert starts, the search with and without starts, the plans; stops at a failure
H=~/aksolve/ir-c-search/step3/scratch/header_d10.sh
O=~/aksolve/ir-c-search/step3/final/d10/c5
P=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/starts $O/nostart $O/plans
cd ~/aksolve/ir-c-search/step3/source
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
step $O/price.log timeout 7200 $PY $X/d2_price.py $O/price.json $P 16 C5
step $O/build.log timeout 5400 $PY $X/d2_build.py $P $O/b_baseline.json $O/build.json 120 C5
step $O/starts/d4_solve.log timeout 5400 $PY $X/d4_solve.py $P $O/build.json $O/starts 600 C5
step $O/nostart/d4_solve.log timeout 5400 $PY $X/d4_solve.py $P none $O/nostart 600 C5
step $O/plans/d6_plans.log timeout 3600 $PY $X/d6_plans.py $O/plans $O/b_baseline.json - $O/starts/C5_8_factored.json $O/nostart/C5_8_factored.json
echo done > $O/DONE
