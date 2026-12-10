#!/bin/bash
# Dissection (pro6000, from ~/aksolve/ir-c-search-m3/source; S1 only, CPU only): compare.py, ablate.py (2 pools x 16
# processes) and ce_order.py on C4 2x4 and C6 2x4, one after the other
F=proto/ir_study/ir_c/results/search/fullayer/dissect
O=~/aksolve/ir-c-search-m3/out/dissect
PY="/home/kaijian/ak_solve_env/bin/python -P"
mkdir -p $O
for c in C4_2x4 C6_2x4; do
  test -f $O/compare_$c.json || bash $F/header.sh $O/compare_$c.log timeout 1800 $PY $F/compare.py $c $O/compare_$c.json
  bash $F/header.sh $O/ablate_$c.log timeout 3600 $PY $F/ablate.py $c $O/ablate_$c.json 16
  bash $F/header.sh $O/ce_order_$c.log timeout 1800 $PY $F/ce_order.py $c $O/ce_order_$c.json
done
date -u +%FT%TZ > $O/DONE
