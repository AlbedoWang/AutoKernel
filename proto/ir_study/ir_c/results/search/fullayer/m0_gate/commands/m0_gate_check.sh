#!/bin/bash
# M0 part 1 checks: each run script with --case C2 (no override) must exit with the frozen message; with --case C4
# --mesh 2x4 each must reach the case construction (it prints "case C4 (N ops), mesh 2x4") and then stop on its missing
# inputs (d2_price is stopped by a 60 s timeout while pricing); execute.target_of on plan JSONs; the unit tests
H=~/aksolve/ir-c-search/step3/scratch/header_m0.sh
O=~/aksolve/ir-c-search/step3/final/fullayer/m0_gate/1_gate
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
N=$O/nonexistent
mkdir -p $O
cd ~/aksolve/ir-c-search/step3/source
run() { tag=$1; shift; $H $O/$tag.log "$@"; echo "$tag: $(grep '^exit:' $O/$tag.log) | $(sed -n '/^----/,$p' $O/$tag.log | grep -v '^----\|^exit:' | tail -2 | tr '\n' ' ' | cut -c1-300)"; }
IFS=";" read -ra LIST <<< "${CASES:-C2 8;C5 8;C4 2x4}"
for c in "${LIST[@]}"; do
  cs=${c% *}; ms=${c#* }
  run d2_price_$cs timeout 60 $PY $X/d2_price.py $N/out.json $N/space.pkl 2 --case $cs --mesh $ms
  run d2_build_$cs timeout 300 $PY $X/d2_build.py $N/space.pkl $N/b.json $N/build.json 10 --case $cs --mesh $ms
  run d4_solve_$cs timeout 300 $PY $X/d4_solve.py $N/space.pkl none $N/run 10 --case $cs --mesh $ms
  run b_baseline_$cs timeout 300 $PY $X/b_baseline.py $N/b.json $N/ref.json 2 --case $cs --mesh $ms
  run d6_plans_$cs timeout 300 $PY $X/d6_plans.py $N/plans $N/b.json - $N/run.json --case $cs --mesh $ms
done
echo '{"case": "C2", "mesh": "8"}' > $O/plan_C2.json
echo '{"case": "C4", "mesh": "2x4"}' > $O/plan_C4.json
[ -n "$ONLY_CASES" ] && exit 0
run execute_C2 $PY -c "import sys; from proto.ir_study.h100_anchor.execute import target_of; print(target_of(['$O/plan_C2.json'], False))"
run execute_C4 $PY -c "import sys; from proto.ir_study.h100_anchor.execute import target_of; print(target_of(['$O/plan_C4.json'], False))"
run execute_old $PY -c "import sys; from proto.ir_study.h100_anchor.execute import target_of; print(target_of(['$HOME/aksolve/ir-c-search/step3/final/d16/3_run/plans/m_d16_winner.json'], False))"
run test_ir_c timeout 3000 $PY -m pytest -q -p no:cacheprovider proto/ir_study/ir_c/test_ir_c.py
run test_search timeout 3000 $PY -m pytest -q -p no:cacheprovider proto/ir_study/ir_c/test_search.py
echo done > $O/DONE
