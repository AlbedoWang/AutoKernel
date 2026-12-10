#!/bin/bash
# usage: header_m3f.sh OUT.log COMMAND...   (run from the clean snapshot ~/aksolve/ir-c-search/m3_final_src_f0ca5d0)
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "gurobipy: $(~/ak_solve_env/bin/python -c 'import gurobipy; print(gurobipy.gurobi.version())')"
  echo "code: clean snapshot of committed HEAD f0ca5d03ea3fbaaaa7bc5409b7ddceef996f770b (git archive f0ca5d0, tar sha256 8048c7adf0c4895ec19279086204c97488746b4abd0ea99d99f8aab21c5a52d6); no uncommitted edits"
  echo "sha256:"; sha256sum proto/ir_study/ir_c/*.py proto/ir_study/ir_c/results/search/twostage/*.py proto/ir_study/common/cost.py autokernel/data/tables/h100/*.jsonl autokernel/data/machines/h100x8.json 2>/dev/null
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
