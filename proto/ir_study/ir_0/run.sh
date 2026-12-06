#!/bin/bash
# usage: run.sh TAG script.py args...   (pro6000, CPU only; log to ~/aksolve/ir-study-20261206/ir_0/logs/TAG.log)
# The environment line of proto/ir_study/README.md §5, run from this agent's own source copy.
cd ~/aksolve/ir-study-20261206/ir_0
SRC=$HOME/aksolve/ir-study-20261206/ir_0/source
export PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
tag=$1; shift
mkdir -p logs
/usr/bin/time -v timeout 600 $HOME/ak_solve_env/bin/python -u -P "$@" > logs/$tag.log 2>&1
echo "exit $?" >> logs/$tag.log
