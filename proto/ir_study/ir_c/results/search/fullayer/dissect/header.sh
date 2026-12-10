#!/bin/bash
# usage: header.sh OUT.log COMMAND...  (from ~/aksolve/ir-c-search-m3/source on pro6000; README section 5 environment)
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "nproc: $(nproc); load: $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "--- version (local worktree, recorded before the sync):"; cat VERSION 2>/dev/null
  echo "--- sha256:"; sha256sum proto/ir_study/ir_c/results/search/twostage/*.py proto/ir_study/ir_c/results/search/fullayer/dissect/*.sh proto/ir_study/ir_c/results/search/fullayer/dissect/*.py proto/ir_study/ir_c/results/search/fullayer/m3_final/*/twostage_*_full.json proto/ir_study/ir_c/results/search/fullayer/m2/1_stage1/*.json proto/ir_study/ir_c/*.py \
    proto/ir_study/common/{cost,cases,catalog,check,signature,plan}.py \
    autokernel/data/tables/h100/*.jsonl autokernel/data/machines/h100x8.json
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
