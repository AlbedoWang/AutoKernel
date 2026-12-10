#!/bin/bash
# M2c step 3: the lossless check (full vs reduced, root method 3) on C6 8, C4 2x4, C6 2x4; then the reduced sizes
H=~/aksolve/ir-c-search/step3/scratch/header_m2c.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m2c
PY="/home/kaijian/ak_solve_env/bin/python -P"
F=proto/ir_study/ir_c/results/search/fullayer
mkdir -p $O/3_check $O/1c_size_reduced
cd ~/aksolve/ir-c-search/step3/source
$H $O/3_check/check_C6_8.log timeout 3000 $PY $F/m2c_check.py $O/3_check/check_C6_8.json 0,1,2 120 3 --case C6 --mesh 8
$H $O/3_check/check_C4_2x4.log timeout 3000 $PY $F/m2c_check.py $O/3_check/check_C4_2x4.json 0,1 120 3 --case C4 --mesh 2x4
$H $O/3_check/check_C6_2x4.log timeout 3000 $PY $F/m2c_check.py $O/3_check/check_C6_2x4.json 0,1 300 3 --case C6 --mesh 2x4
for t in "C6 2x4" "C6 8"; do set -- $t
  $H $O/1c_size_reduced/size_$1_$2.log timeout 3000 $PY $F/m2c_size.py $O/1c_size_reduced/size_$1_$2.json --case $1 --mesh $2
done
echo done > $O/DONE_3
