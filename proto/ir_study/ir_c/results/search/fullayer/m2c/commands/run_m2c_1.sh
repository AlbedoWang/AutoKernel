#!/bin/bash
# M2c steps 1-2: the size breakdown (C6 2x4, C6 8, C4 2x4) and the C6 2x4 measurement solves (lambda 0)
H=~/aksolve/ir-c-search/step3/scratch/header_m2c.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2c
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/1_size $O/2_measure
cd ~/aksolve/ir-c-search/step3/source
$H $O/2_measure/measure_C6_2x4.log timeout 3000 $PY $F/m2c_measure.py $O/2_measure/measure_C6_2x4.json $O/2_measure/grb 0.0 2:600,1:300,3:300 --case C6 --mesh 2x4 &
for t in "C6 2x4" "C6 8" "C4 2x4"; do set -- $t
  $H $O/1_size/size_$1_$2.log timeout 3000 $PY $F/m2c_size.py $O/1_size/size_$1_$2.json --case $1 --mesh $2
done
wait
echo done > $O/DONE_1
