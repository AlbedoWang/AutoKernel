#!/bin/bash
# D15 validation in order (stop at the first failure), then the C5 1800 s run with the 23 starts
H=~/aksolve/ir-c-search/step3/scratch/header_d15.sh
O=~/aksolve/ir-c-search/step3/final/d15
F=~/aksolve/ir-c-search/step3/final/d6
P8=~/aksolve/ir-c-search/step3/d8/space_C2_8_reprice.pkl
P2=~/aksolve/ir-c-search/step3/d10/space_C2_8.pkl
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
B10=~/aksolve/ir-c-search/step3/final/d10/2_price/build.json
R=~/aksolve/ir-c-search/step3/final/d13/5_run/starts/C5_8_factored.json
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/1_rows $O/2_t3 $O/3_spearman $O/4_c5 $O/5_run/starts
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
cd ~/aksolve/ir-c-search/step3/source
step $O/1_rows/rows.log timeout 3600 $PY $X/d9_rows.py $O/1_rows/rows.json $P8 $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json
step $O/1_rows/gate.log timeout 300 $PY $X/d15_gate.py rows $O/1_rows/rows.json
step $O/2_t3/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
step $O/2_t3/c_experts.log timeout 3000 $PY $X/c_experts.py $O/2_t3/c_experts.json
step $O/2_t3/gate.log timeout 300 $PY $X/d15_gate.py cexp $O/2_t3/c_experts.json
step $O/3_spearman/fixed.log timeout 2400 $PY $X/d8_fixed.py $P2 $B10 $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/3_spearman/fixed.json
step $O/4_c5/build.log timeout 7200 $PY $X/d2_build.py $P5 ~/aksolve/ir-c-search/step3/final/d10/c5/b_baseline.json $O/4_c5/build.json 120 C5
step $O/4_c5/gate.log timeout 300 $PY $X/d15_gate.py build $O/4_c5/build.json
step $O/4_c5/fixed.log timeout 3600 $PY $X/d15_fixed.py $P5 $R $O/4_c5/fixed.json
step $O/5_run/starts/d4_solve.log timeout 5400 $PY $X/d4_solve.py $P5 $O/4_c5/build.json $O/5_run/starts 1800 C5
echo done > $O/DONE
