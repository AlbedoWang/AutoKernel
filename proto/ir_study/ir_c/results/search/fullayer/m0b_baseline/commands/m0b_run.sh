#!/bin/bash
# M0b steps 3-5: b_baseline (coordinate-descent weight starts) on C4 / C6 x 2x4 / flat 8 over every lowerable expert;
# then per case x mesh the fence check of the top 5 and the GEMM table status at the final placements (m0_gemm.py)
H=~/aksolve/ir-c-search/step3/scratch/header_m0b.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m0b_baseline
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/2_baseline $O/3_fence $O/4_gemm
cd ~/aksolve/ir-c-search/step3/source
for cs in C4 C6; do for ms in 2x4 8; do
  ( t=${cs}_${ms}
    $H $O/2_baseline/b_baseline_$t.log timeout 3600 $PY $X/b_baseline.py $O/2_baseline/b_baseline_$t.json - 16 --case $cs --mesh $ms
    if grep -q "^exit: 0$" $O/2_baseline/b_baseline_$t.log; then
      $H $O/3_fence/fence_$t.log timeout 3600 $PY $F/m0b_fence.py $O/2_baseline/b_baseline_$t.json $O/3_fence/fence_$t.json 5 --case $cs --mesh $ms
      $H $O/4_gemm/gemm_$t.log timeout 3600 $PY $F/m0_gemm.py $O/2_baseline/b_baseline_$t.json $O/4_gemm/gemm_$t.json --case $cs --mesh $ms
    fi ) &
done; done
wait
echo done > $O/DONE
