#!/bin/bash
# No-GPU regression of the MLA-leaf change on pro6000: the old tree (git archive 7048280) and the new one (the
# prototype/ir-c-mla-leaf worktree) price, with the current h100 tables (no fa3_qv rows), every C2 / C5 expert program of
# experts.py at its b_baseline start (d6_plans.py: fused, best 1/N placement) and every row of a solve JSON (C5: the D13
# pool, C2: the D10 starts run), then run the tests that cover dispatch / leaf / cost.  One tree after the other.
# usage (pro6000): bash ~/aksolve/ir-c-mla/new/source/proto/ir_study/ir_c/results/search/h100_calib/mla_leaf/regression/run_regression.sh
B=~/aksolve/ir-c-mla
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
H="bash $B/new/source/proto/ir_study/ir_c/results/search/h100_calib/mla_leaf/regression/header.sh"
TESTS="proto/ir_study/common/test_cost.py proto/ir_study/common/test_noncausal.py proto/ir_study/common/test_mla.py proto/ir_study/ir_c/test_search.py"
for v in old new; do
  cd $B/$v/source || exit 1
  O=$B/out/$v
  mkdir -p $O/c5 $O/c2
  $H $O/c5/d6_plans.log timeout 1800 $PY $X/d6_plans.py $O/c5 $X/d10/c5/b_baseline.json - $X/d13/5_run/starts/C5_8_factored.json
  $H $O/c2/d6_plans.log timeout 1800 $PY $X/d6_plans.py $O/c2 $X/d9/c/b_baseline.json - $X/d10/4_search/starts/C2_8_factored.json
  $H $O/tests.log timeout 3600 $PY -m pytest -q -rA -p no:cacheprovider -n 8 $TESTS
done
echo done > $B/out/DONE
