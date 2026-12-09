#!/bin/bash
# D8: the two MILP fixes, fixed-program checks only (pro6000), in sequence
H=~/aksolve/ir-c-search/step3/scratch/header_d8.sh
O=~/aksolve/ir-c-search/step3/final/d8_fix
F=~/aksolve/ir-c-search/step3/final/d6
OLD=~/aksolve/ir-c-search/step3/d6/space_C2_8.pkl
NEWP=~/aksolve/ir-c-search/step3/d8/space_C2_8_reprice.pkl
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
B=~/aksolve/ir-c-search/step3/base_09bfaa3
N=~/aksolve/ir-c-search/step3/source
cd $B && $H $O/identity_before.log timeout 1800 $PY $X/d2_identity.py 16
cd $N && $H $O/identity_after.log timeout 1800 $PY $X/d2_identity.py 16
cd $B && $H $O/reprice_before.log timeout 1800 $PY $X/d8_reprice.py $OLD $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/reprice_before.json
cd $B && $H $O/fixed_before.log timeout 2400 $PY $X/d8_fixed.py $OLD $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/fixed_before.json
cd $B && $H $O/fixed_fix1.log timeout 2400 $PY $X/d8_fixed.py $NEWP $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/fixed_fix1.json
cd $N && $H $O/fixed_fix2.log timeout 2400 $PY $X/d8_fixed.py $OLD $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/fixed_fix2.json
cd $N && $H $O/fixed_both.log timeout 2400 $PY $X/d8_fixed.py $NEWP $F/build.json $F/starts/C2_8_factored.json $F/nostart/C2_8_factored.json $O/fixed_both.json
cd $N && $H $O/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
cd $N && $H $O/t3_realization.log timeout 3000 $PY $X/realization/t3_realization.py $O/t3_realization.json
cd $N && $H $O/c_experts.log timeout 3000 $PY $X/c_experts.py $O/c_experts.json
echo done > $O/DONE
