#!/bin/bash
# usage: run.sh TAG script.py args...  (pro6000; README §5 env; log to ~/aksolve/ir-study-20261206/ir_b/logs/TAG.log)
cd ~/aksolve/ir-study-20261206/ir_b/source
SRC=$PWD
export PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
tag=$1; shift
mkdir -p ../logs
timeout 600 $HOME/ak_solve_env/bin/python -u -P "$@" > ../logs/$tag.log 2>&1
echo "exit $?" >> ../logs/$tag.log
