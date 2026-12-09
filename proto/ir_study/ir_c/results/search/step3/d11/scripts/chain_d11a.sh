#!/bin/bash
# D11 validation: (i) the forest encoding on C2's and C5's candidate graphs (200 instances per part), (ii) the C2 LP
# relaxation on the D11 code and on 00f7669, T3, the fixed programs (d8_fixed) and c_experts; stops at a failure
H=~/aksolve/ir-c-search/step3/scratch/header_d11.sh
O=~/aksolve/ir-c-search/step3/final/d11/1_valid
P2=~/aksolve/ir-c-search/step3/d10/space_C2_8.pkl
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
F=~/aksolve/ir-c-search/step3/final/d6
B10=~/aksolve/ir-c-search/step3/final/d10/2_price/build.json
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O
step() { log=$1; shift; $H $log "$@"; grep -q "^exit: 0$" $log || { echo "stopped at $log" > $O/STOPPED; exit 1; }; }
cd ~/aksolve/ir-c-search/step3/source
step $O/forest_C2.log timeout 1800 $PY $X/d11_forest.py $O/forest_C2.json $P2 C2 200 0
step $O/forest_C5.log timeout 1800 $PY $X/d11_forest.py $O/forest_C5.json $P5 C5 200 0
step $O/rootlp_new.log timeout 3000 $PY $X/d11_rootlp.py $O/rootlp_new.json $P2 C2
cd ~/aksolve/ir-c-search/step3/base_00f7669
step $O/rootlp_old.log timeout 3000 $PY $X/d11_rootlp.py $O/rootlp_old.json $P2 C2
cd ~/aksolve/ir-c-search/step3/source
step $O/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
step $O/c_experts.log timeout 3000 $PY $X/c_experts.py $O/c_experts.json
step $O/fixed.log timeout 2400 $PY $X/d8_fixed.py $P2 $B10 $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/fixed.json
echo done > $O/DONE
