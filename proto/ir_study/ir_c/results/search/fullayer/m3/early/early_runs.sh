#!/bin/bash
# M3 early official runs (pro6000, from ~/aksolve/ir-c-search-m3/source): twostage/run_twostage.py seeded with M2's
# saved Stage 1 skeletons (--stage1-json fullayer/m2/1_stage1/stage1_<case>_<mesh>.json), budget 240 s, 16 processes,
# seed 0, on C4 2x4, C4 8, C6 8, one after the other
F=proto/ir_study/ir_c/results/search/fullayer
O=~/aksolve/ir-c-search-m3/out/early
PY="/home/kaijian/ak_solve_env/bin/python -P"
for cm in "C4 2x4" "C4 8" "C6 8"; do
  set -- $cm
  bash $F/m3/early/header.sh $O/run_$1_$2.log timeout 3600 $PY proto/ir_study/ir_c/results/search/twostage/run_twostage.py \
    $O/$1_$2 --case $1 --mesh $2 --budget 240 --procs 16 --seed 0 --stage1-json $F/m2/1_stage1/stage1_$1_$2.json
done
date -u +%FT%TZ > $O/DONE
