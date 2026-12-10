#!/bin/bash
# The M0 GEMM batch on the 8xH100 box, from ~/ak (the ir-c-search worktree rsynced without .git), launched by run_gemm.sh
# under nohup flock ~/.gpu.lock: calib_micro.py gemm on shapes.json (no plans: no leaf part), the log with run.sh's
# header; LOCK_ACQUIRED / BATCH_END stamps next to run_gemm.sh's LOCK_REQUEST stamp (the GPU-lock wait).
set -u
O=$HOME/m0_out
B=proto/ir_study/ir_c/results/search/fullayer/m0_gemm/box
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 AK_VERSION_FILE=$B/version.txt
proto/ir_study/h100_anchor/run.sh $O/gemm.log timeout 3600 torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.calib_micro \
  gemm $O/gemm.json $B/shapes.json
echo "exit: $?" >> $O/gemm.log
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
