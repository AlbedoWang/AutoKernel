#!/bin/bash
# M0: isolate the test_cost failures: the same source with (A) HEAD programs.py + HEAD leaf_tables.jsonl,
# (B) HEAD programs.py + the current leaf_tables.jsonl, (C) the current source (programs.py fix + current table)
H=~/aksolve/ir-c-search/step3/scratch/header_m0.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m0_gate/4_tests/isolate
PY="/home/kaijian/ak_solve_env/bin/python -P"
mkdir -p $O
cd ~/aksolve/ir-c-search
for v in A B; do
  rm -rf m0_tc_$v && cp -a step3/source m0_tc_$v && cp programs.py m0_tc_$v/proto/ir_study/ir_c/programs.py
  [ $v = A ] && cp leaf_tables.jsonl m0_tc_$v/autokernel/data/tables/h100/leaf_tables.jsonl
done
for v in A B; do (cd m0_tc_$v && $H $O/test_cost_$v.log timeout 1200 $PY -m pytest -q -p no:cacheprovider proto/ir_study/common/test_cost.py) & done
wait
echo done > $O/DONE
