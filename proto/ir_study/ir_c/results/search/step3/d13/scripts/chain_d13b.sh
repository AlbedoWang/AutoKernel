#!/bin/bash
# D13: the C2 model / LP against D11, the C5 rebuild + 23 starts (gate), D9's pool programs, then the 1800 s C5
# measurement run with the starts and its plans; stops at a failure
H=~/aksolve/ir-c-search/step3/scratch/header_d13.sh
O=~/aksolve/ir-c-search/step3/final/d13
P2=~/aksolve/ir-c-search/step3/d10/space_C2_8.pkl
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/2_c2 $O/3_c5 $O/4_legal $O/5_run/starts $O/5_run/plans
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
cd ~/aksolve/ir-c-search/step3/source
step $O/2_c2/rootlp.log timeout 3000 $PY $X/d11_rootlp.py $O/2_c2/rootlp.json $P2 C2
step $O/3_c5/build.log timeout 7200 $PY $X/d2_build.py $P5 ~/aksolve/ir-c-search/step3/final/d10/c5/b_baseline.json $O/3_c5/build.json 120 C5
step $O/3_c5/gate.log timeout 600 $PY ../scratch/d13_gate.py $O/3_c5/build.json
step $O/4_legal/legal.log timeout 3600 $PY $X/d12_legal.py $O/4_legal/legal.json $P2 ~/aksolve/ir-c-search/step3/final/d9/c/nostart/diag/pool_programs.json 120
step $O/5_run/starts/d4_solve.log timeout 5400 $PY $X/d4_solve.py $P5 $O/3_c5/build.json $O/5_run/starts 1800 C5
step $O/5_run/plans/d6_plans.log timeout 3600 $PY $X/d6_plans.py $O/5_run/plans ~/aksolve/ir-c-search/step3/final/d10/c5/b_baseline.json - $O/5_run/starts/C5_8_factored.json
echo done > $O/DONE
