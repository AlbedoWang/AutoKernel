#!/bin/bash
# usage: header_r.sh OUT.log COMMAND...   (from a source dir: step3/source, or step3/base_e4a478a for the HEAD baseline)
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "gurobipy: $(~/ak_solve_env/bin/python -c 'import gurobipy; print(gurobipy.gurobi.version())')"
  case "$PWD" in *base_00f7669) echo "worktree: 00f7669 as committed (the D10 code, subset forest rows)";; *) echo "worktree: HEAD 00f7669 (prototype/ir-c-search) + the D11 changes (d11/*/version.txt)";; esac
  echo "sha256:"; sha256sum proto/ir_study/ir_c/*.py proto/ir_study/ir_c/results/search/step3/*.py proto/ir_study/common/cost.py proto/ir_study/h100_anchor/{reprice,plans,summary}.py autokernel/data/tables/h100/*.jsonl autokernel/data/machines/h100x8.json 2>/dev/null
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
