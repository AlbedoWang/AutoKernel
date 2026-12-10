#!/bin/bash
# usage: header_m3f.sh OUT.log COMMAND...   (run from the clean snapshot ~/aksolve/ir-c-search/m2d_src_360c322)
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "gurobipy: $(~/ak_solve_env/bin/python -c 'import gurobipy; print(gurobipy.gurobi.version())')"
  echo "code: clean snapshot of committed HEAD 360c3226cf1769ceeef4764703fa2574a71690e0 (git archive 360c322, tar sha256 850e4f7bdb88f0c4ecf5485aa9c154a20246780d2e7833ecbf979d629fe2fcc7); the M2d scripts run from ~/aksolve/ir-c-search/m2d_scripts (outside the snapshot): sha256 below"; sha256sum ~/aksolve/ir-c-search/m2d_scripts/*.py
  echo "sha256:"; sha256sum proto/ir_study/ir_c/*.py proto/ir_study/ir_c/results/search/twostage/*.py proto/ir_study/common/cost.py autokernel/data/tables/h100/*.jsonl autokernel/data/machines/h100x8.json 2>/dev/null
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
