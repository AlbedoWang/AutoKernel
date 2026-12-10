#!/bin/bash
# M0: the unit tests the programs.py change can affect (every test importing ir_c/programs.py), unchanged
H=~/aksolve/ir-c-search/step3/scratch/header_m0.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m0_gate/4_tests
PY="/home/kaijian/ak_solve_env/bin/python -P"
mkdir -p $O
cd ~/aksolve/ir-c-search/step3/source
for t in ir_c/test_ir_c ir_c/test_egraph_v2 ir_c/test_search common/test_cost common/test_noncausal; do
  $H $O/$(basename $t).log timeout 3600 $PY -m pytest -q -p no:cacheprovider proto/ir_study/$t.py &
done
wait
echo done > $O/DONE
