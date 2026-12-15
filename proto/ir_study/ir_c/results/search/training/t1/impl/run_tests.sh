#!/bin/bash
# T1 implementation: the targeted existing tests (PLAN_t1_frontend.md section 8) on HEAD's source and on the changed
# source, one file at a time, 8 cores (taskset), 900 s per file; plus the new test on the changed source.
# usage: bash run_tests.sh head|new OUTDIR
V=$1; OUT=$(realpath -m "$2"); mkdir -p "$OUT"
SRC=$HOME/aksolve/ir-study-20261206/t1_impl/$V/source
export PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= AK_PRICE_WORKERS=8
FILES="tests/unit/test_workloads_v2.py tests/unit/test_entry.py tests/unit/test_egraph.py
proto/ir_study/common/test_cost.py proto/ir_study/common/test_check.py proto/ir_study/common/test_mla.py
proto/ir_study/common/test_catalog.py proto/ir_study/common/test_noncausal.py
proto/ir_study/ir_c/test_ir_c.py proto/ir_study/ir_c/test_twostage.py proto/ir_study/ir_c/test_search.py
proto/ir_study/ir_c/test_egraph_v2.py tests/unit/test_cluster.py"
[ "$V" = new ] && FILES="$FILES tests/unit/test_workloads_train.py"
cd "$SRC"
for f in $FILES; do
  tag=$(echo "$f" | tr '/' '_' | sed 's/\.py$//')
  start=$(date +%s)
  timeout 900 taskset -c 8-15 $HOME/ak_solve_env/bin/python -P -m pytest -q -p no:cacheprovider -rA "$f" > "$OUT/$tag.log" 2>&1
  rc=$?
  echo "$f rc=$rc seconds=$(( $(date +%s) - start )) $(tail -1 "$OUT/$tag.log")" | tee -a "$OUT/summary.txt"
done
