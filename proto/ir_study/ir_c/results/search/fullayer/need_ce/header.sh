#!/bin/bash
# usage: header.sh OUT.log COMMAND...  (from ~/aksolve/need_ce/{old,new}/source on pro6000; README section 5 environment)
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "--- version:"; cat VERSION 2>/dev/null
  echo "--- sha256:"; sha256sum proto/ir_study/common/cost.py proto/ir_study/h100_anchor/execute.py \
    proto/ir_study/ir_c/results/search/fullayer/need_ce/*.py proto/ir_study/ir_c/*.py autokernel/data/tables/h100/*.jsonl
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
