#!/bin/bash
# M4 final, step 1 (pro6000, from ~/aksolve/ir-c-search-m3/source): the executable-objective search on C4 2x4 --
# twostage/run_twostage.py --objective unfused (Stage 2 and every report row priced by the unfused pipeline: unpack,
# every kernel own, weight_coord_descent, S1), seeded with M2's saved Stage 1 skeletons as M3b, 240 s, 16 processes,
# seed 0
F=proto/ir_study/ir_c/results/search/fullayer
O=~/aksolve/ir-c-search-m3/out/m4_final
PY="/home/kaijian/ak_solve_env/bin/python -P"
mkdir -p $O
bash $F/m4_final/header.sh $O/run_C4_2x4_unfused.log timeout 3600 $PY proto/ir_study/ir_c/results/search/twostage/run_twostage.py \
  $O/C4_2x4_unfused --case C4 --mesh 2x4 --budget 240 --procs 16 --seed 0 --objective unfused \
  --stage1-json $F/m2/1_stage1/stage1_C4_2x4.json
date -u +%FT%TZ > $O/DONE_unfused
