#!/bin/bash
# usage: header.sh OUT.log COMMAND...  (from ~/aksolve/ir-c-search-m0/source on pro6000)
# OUT.log: date, host, dir, python, the worktree version file (VERSION), sha256 of the code and tables the run reads, env,
# command; then COMMAND's output and its exit status, in the README section 5 environment.
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "--- version (local worktree, recorded before the sync):"; cat VERSION 2>/dev/null
  echo "--- sha256:"; sha256sum proto/ir_study/h100_anchor/mlp_gemm_calls.py proto/ir_study/common/{cost,cases,builders,plan}.py \
    proto/ir_study/ir_c/{space,ir,lower,experts,programs,factored}.py autokernel/price/{leaf,leaf_tables}.py \
    autokernel/runtime/dispatch.py autokernel/data/tables/h100/*.jsonl autokernel/data/machines/h100x8.json 2>/dev/null
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
