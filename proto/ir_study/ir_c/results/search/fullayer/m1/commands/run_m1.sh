#!/bin/bash
# M1 final runs (results under final/fullayer/m1/): coarsening; SpatialSpace timing (alone, C4 then C6); then the
# expert mapping, the zigzag experts, the dedupe checks and the unit tests in parallel
H=~/aksolve/ir-c-search/step3/scratch/header_m1.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m1
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
B=~/aksolve/ir-c-search/step3/final/fullayer/m0b_baseline/2_baseline
mkdir -p $O/2_coarsen $O/3_experts $O/4_spatial $O/5_zigzag $O/1b_lost $O/6_tests
cd ~/aksolve/ir-c-search/step3/source
for cs in C4 C6; do $H $O/2_coarsen/coarsen_$cs.log timeout 1800 $PY $F/m1_coarsen.py $O/2_coarsen/coarsen_$cs.json --case $cs & done
wait
for cs in C4 C6; do $H $O/4_spatial/spatial_${cs}_2x4.log timeout 1800 $PY $F/m1_spatial.py $O/4_spatial/spatial_${cs}_2x4.json 16 --case $cs --mesh 2x4; done
for cs in C4 C6; do
  $H $O/3_experts/experts_${cs}_2x4.log timeout 3600 $PY $F/m1_experts.py $B/b_baseline_${cs}_2x4.json $O/3_experts/experts_${cs}_2x4.json --case $cs --mesh 2x4 &
  $H $O/5_zigzag/zigzag_${cs}_2x4.log timeout 3600 $PY $F/m1_zigzag.py $O/5_zigzag/zigzag_${cs}_2x4.json --case $cs --mesh 2x4 &
  for ms in 2x4 4x2; do
    $H $O/1b_lost/lost_${cs}_small_$ms.log timeout 3600 $PY $F/m1_lost.py $O/1b_lost/lost_${cs}_small_$ms.json --case $cs --mesh $ms &
  done
done
$H $O/1b_lost/mixed_C4_small_2x4_ulysses_sp.log timeout 3600 $PY $F/m1_mixed.py $O/1b_lost/mixed_C4_small_2x4_ulysses_sp.json "ulysses|sp" --case C4 --mesh 2x4 &
$H $O/1b_lost/mixed_C6_small_2x4_tpsp_sp.log timeout 3600 $PY $F/m1_mixed.py $O/1b_lost/mixed_C6_small_2x4_tpsp_sp.json "tpsp|sp" --case C6 --mesh 2x4 &
for t in ir_c/test_twostage ir_c/test_ir_c ir_c/test_search ir_c/test_egraph_v2 common/test_cost; do
  $H $O/6_tests/$(basename $t).log timeout 3600 $PY -m pytest -q -p no:cacheprovider proto/ir_study/$t.py &
done
wait
echo done > $O/DONE
