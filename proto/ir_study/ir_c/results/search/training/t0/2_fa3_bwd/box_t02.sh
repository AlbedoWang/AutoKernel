#!/bin/bash
# T0.2, one batch on the 8xH100 box from ~/ak_t0 (run_t0.sh, under nohup flock ~/.gpu.lock), NVLS on:
#   0 the NVLS gate (training/t0/nvls_gate.sh); unhealthy -> stop
#   1-2 build_fa3_bwd.sh: back up ak_env's / titan_env's flash_attn_3, build FA3 c3d14b2 with BACKWARD, install into
#       both; a build failure (exit != 0) -> stop after recording it
#   3 check_fa3_bwd.py (torchrun 8 ranks, ak_env)
#   4 the fa3_qv regression: calib_micro.py leaf --check on h100_calib/mla_leaf/calls/check_calls.json, summarized by
#     mla_leaf/box/summary.py, then compared row by row with the summary before this build
#     (p4_native_audit/fa3/box/out/install/check_after_summary.log)
#   5 summarize.py -> check_summary.log, fa3_bwd_support.json
# Two batches: MODE build (0, 1-2) and MODE check (0, 3-5; the check batch also copies the build batch's build.log,
# ~/t0_out/t02_build/build.log, for the summary).
# usage (box): bash box_t02.sh OUT_DIR build|check
set -u
O=$1; MODE=$2; mkdir -p $O
T=proto/ir_study/ir_c/results/search/training/t0
S=$T/2_fa3_bwd
RL=proto/ir_study/ir_c/results/search/h100_calib/mla_leaf
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
finish() { date -u +BATCH_END_%FT%TZ >> $O/lock.txt; date -u +%FT%TZ > $O/DONE; exit $1; }
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
bash $T/nvls_gate.sh $O || { echo "NVLS unhealthy: stopped" >> $O/lock.txt; finish 1; }
if [ $MODE = build ]; then
  bash $S/build_fa3_bwd.sh $O; rc=$?
  echo "build exit: $rc" >> $O/build.log
  [ $rc != 0 ] && echo "build failed: stopped" >> $O/lock.txt
  finish $rc
fi
cp $HOME/t0_out/t02_build/build.log $O/build.log
proto/ir_study/h100_anchor/run.sh $O/check_fa3_bwd.log timeout 3600 torchrun --nproc_per_node=8 $S/check_fa3_bwd.py \
  $O/check_fa3_bwd.json > /dev/null
echo "exit: $?" >> $O/check_fa3_bwd.log
proto/ir_study/h100_anchor/run.sh $O/fa3_qv_check.log timeout 1800 torchrun --nproc_per_node=8 \
  -m proto.ir_study.h100_anchor.calib_micro leaf $O/fa3_qv_check.json $RL/calls/check_calls.json --check > /dev/null
echo "exit: $?" >> $O/fa3_qv_check.log
mkdir -p $O/fa3_qv_sum/check && cp $O/fa3_qv_check.json $O/fa3_qv_sum/check/check.json
python3 -I $RL/box/summary.py $O/fa3_qv_sum check > $O/fa3_qv_check_summary.log 2>&1
echo "summary exit: $?" >> $O/fa3_qv_check_summary.log
python3 $S/summarize.py $O > $O/summarize.log 2>&1; echo "exit: $?" >> $O/summarize.log
finish 0
