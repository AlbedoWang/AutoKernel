#!/bin/bash
# M0c step 2 (pro6000, from ~/aksolve/ir-c-search-m0c/source): M0b's steps on the fixed expert list -- b_baseline
# (coordinate-descent weight starts, 16 processes) per case x mesh, then the fence check of the top 5 (m0b_fence.py:
# strict = the faster of fenced / fence-free) and the GEMM table status at the final placements (m0_gemm.py), then the
# summary (m0b_summary.py); the four case x mesh pipelines in parallel, as M0b's m0b_run.sh
D=proto/ir_study/ir_c/results/search/fullayer/m0c
H=$D/header.sh
O=~/aksolve/ir-c-search-m0c/out
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/2_baseline $O/3_fence $O/4_gemm $O/5_summary
for cs in C4 C6; do for ms in 2x4 8; do
  ( t=${cs}_${ms}
    bash $H $O/2_baseline/b_baseline_$t.log timeout 3600 $PY $X/b_baseline.py $O/2_baseline/b_baseline_$t.json - 16 --case $cs --mesh $ms
    if grep -q "^exit: 0$" $O/2_baseline/b_baseline_$t.log; then
      bash $H $O/3_fence/fence_$t.log timeout 3600 $PY $F/m0b_fence.py $O/2_baseline/b_baseline_$t.json $O/3_fence/fence_$t.json 5 --case $cs --mesh $ms
      bash $H $O/4_gemm/gemm_$t.log timeout 3600 $PY $F/m0_gemm.py $O/2_baseline/b_baseline_$t.json $O/4_gemm/gemm_$t.json --case $cs --mesh $ms
    fi ) &
done; done
wait
bash $H $O/5_summary/summary.log $PY $F/m0b_summary.py $O $F/m0_gate/2_probe
echo done > $O/DONE_step2
