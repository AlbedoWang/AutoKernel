#!/bin/bash
# M2: the Stage 1 memory probe (C4 / C6 x 2x4 / 8, one after another), then test_twostage alone (per-test durations)
H=~/aksolve/ir-c-search/step3/scratch/header_m2.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/3_rss $O/0_durations
cd ~/aksolve/ir-c-search/step3/source
for cs in C4 C6; do for ms in 2x4 8; do
  $H $O/3_rss/rss_${cs}_${ms}.log timeout 1800 $PY $F/m2_rss.py $O/3_rss/rss_${cs}_${ms}.json 0,2 --case $cs --mesh $ms
done; done
$H $O/0_durations/test_twostage_after.log timeout 3600 $PY -m pytest -q -p no:cacheprovider --durations=0 proto/ir_study/ir_c/test_twostage.py
echo done > $O/DONE_B
