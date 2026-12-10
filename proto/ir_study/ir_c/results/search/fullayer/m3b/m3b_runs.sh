#!/bin/bash
# M3b runs (pro6000, from ~/aksolve/ir-c-search-m3/source): the Stage 2 tests (C4 small), the M6 reach probe on the
# early #1s, then twostage/run_twostage.py with M5 / M6 / cost-aware hotspots / the budget estimator, seeded with M2's saved
# Stage 1 skeletons (--stage1-json fullayer/m2/1_stage1/stage1_<case>_<mesh>.json), budget 240 s, 16 processes, seed 0,
# on C4 2x4, C4 8, C6 8, one after the other (as fullayer/m3/early)
F=proto/ir_study/ir_c/results/search/fullayer
O=~/aksolve/ir-c-search-m3/out/m3b
PY="/home/kaijian/ak_solve_env/bin/python -P"
mkdir -p $O
bash $F/m3b/header.sh $O/test_stage2.log timeout 1800 $PY -m pytest -q -p no:cacheprovider --durations=0 \
  proto/ir_study/ir_c/test_twostage_stage2.py
for t in C4_2x4 C4_8; do
  bash $F/m3b/header.sh $O/reach_$t.log timeout 1800 $PY $F/m3b/reach_probe.py \
    $F/m3/early/out/$t/twostage_${t}_full.json $O/reach_$t.json
done
for cm in "C4 2x4" "C4 8" "C6 8"; do
  set -- $cm
  bash $F/m3b/header.sh $O/run_$1_$2.log timeout 3600 $PY proto/ir_study/ir_c/results/search/twostage/run_twostage.py \
    $O/$1_$2 --case $1 --mesh $2 --budget 240 --procs 16 --seed 0 --stage1-json $F/m2/1_stage1/stage1_$1_$2.json
done
date -u +%FT%TZ > $O/DONE
