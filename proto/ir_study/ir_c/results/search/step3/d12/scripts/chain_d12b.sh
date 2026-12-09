#!/bin/bash
# D12: C2's set changed -> T3, c_experts (and the C2 LP relaxation for the record); then check 2 (C5 rebuild + the 23
# starts) and check 3 (D9's pool programs with x fixed); stops at a failure
H=~/aksolve/ir-c-search/step3/scratch/header_d12.sh
O=~/aksolve/ir-c-search/step3/final/d12
P2=~/aksolve/ir-c-search/step3/d10/space_C2_8.pkl
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/1_c2 $O/2_c5 $O/3_legal
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
cd ~/aksolve/ir-c-search/step3/source
step $O/1_c2/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
step $O/1_c2/c_experts.log timeout 3000 $PY $X/c_experts.py $O/1_c2/c_experts.json
step $O/1_c2/rootlp.log timeout 3000 $PY $X/d11_rootlp.py $O/1_c2/rootlp.json $P2 C2
step $O/2_c5/build.log timeout 7200 $PY $X/d2_build.py $P5 ~/aksolve/ir-c-search/step3/final/d10/c5/b_baseline.json $O/2_c5/build.json 120 C5
step $O/3_legal/legal.log timeout 3600 $PY $X/d12_legal.py $O/3_legal/legal.json $P2 ~/aksolve/ir-c-search/step3/final/d9/c/nostart/diag/pool_programs.json 120
echo done > $O/DONE_B
