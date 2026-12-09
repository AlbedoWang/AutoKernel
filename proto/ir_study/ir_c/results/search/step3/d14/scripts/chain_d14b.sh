#!/bin/bash
# D14: the waits tables and splits (post-processing), the pipelined edges of o (model rebuilt)
H=~/aksolve/ir-c-search/step3/scratch/header_d14.sh
O=~/aksolve/ir-c-search/step3/final/d14
P5=~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl
R=~/aksolve/ir-c-search/step3/final/d13
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
mkdir -p $O/4_pipe
cd ~/aksolve/ir-c-search/step3/source
$H $O/1_diag/waits.log timeout 600 $PY $X/d14_waits.py $O/1_diag o ulysses
$H $O/4_pipe/pipe.log timeout 3600 $PY $X/d14_pipe.py $P5 $R/5_run/starts/C5_8_factored.json $O/1_diag/timeline_o.csv $O/4_pipe/pipe.json
echo done > $O/DONE_B
