#!/bin/bash
# usage: header.sh OUT.log COMMAND...  (from a source tree on pro6000: ~/aksolve/ir-c-mla/{old,new}/source)
# Writes OUT.log's header (date, host, dir, python / gurobipy, the tree's version file, sha256 of the code and tables the
# pricing reads, env, command), then runs COMMAND in the README section 5 environment with its output and exit appended.
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "gurobipy: $(~/ak_solve_env/bin/python -c 'import gurobipy; print(gurobipy.gurobi.version())')"
  echo "tree: $(cat TREE_VERSION 2>/dev/null)"
  echo "sha256:"; sha256sum autokernel/runtime/{dispatch,lib}.py autokernel/price/leaf.py proto/ir_study/common/cost.py \
    proto/ir_study/h100_anchor/{calib_micro,execute,tables}.py proto/ir_study/ir_c/*.py \
    proto/ir_study/ir_c/results/search/step3/d6_plans.py autokernel/data/tables/h100/*.jsonl \
    autokernel/data/machines/h100x8.json 2>/dev/null
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
