#!/bin/bash
# usage: header_m5.sh OUT.log COMMAND...   (run from ~/aksolve/ir-c-search/m5_fa3_run_6bb7fc2: the clean 6bb7fc2 snapshot with only the four M0c 2x4 files replaced; fullayer/m3_final/commands/header_m3f.sh with the code line and the M0c lines changed)
out=$1; shift
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "dir: $PWD"; echo "python: $(~/ak_solve_env/bin/python --version 2>&1)"
  echo "gurobipy: $(~/ak_solve_env/bin/python -c 'import gurobipy; print(gurobipy.gurobi.version())')"
  echo "code: clean snapshot of committed HEAD 6bb7fc284829865da940b3a95f05869c67483c45 (git archive 6bb7fc2, tar sha256 2dc6749c35940c32a984f46f40687d62a5c75efa2151326df9ae3dff2c30cf06); no code edits; data replaced (coordinator option A): the M0c expert baseline rerun under this table (fullayer/m5_fa3/m0c_out):"; cat REPLACED_M0C.txt
  echo "sha256:"; sha256sum proto/ir_study/ir_c/*.py proto/ir_study/ir_c/results/search/twostage/*.py proto/ir_study/common/cost.py autokernel/data/tables/h100/*.jsonl autokernel/data/machines/h100x8.json 2>/dev/null
  echo "env: PYTHONPATH=\$PWD:\$HOME/aksolve/pylib_dit:\$HOME/aksolve/pylib_titan:\$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="
  echo "command: $*"; echo "----"
} > "$out"
PYTHONPATH=$PWD:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$@" >> "$out" 2>&1
echo "exit: $?" >> "$out"
