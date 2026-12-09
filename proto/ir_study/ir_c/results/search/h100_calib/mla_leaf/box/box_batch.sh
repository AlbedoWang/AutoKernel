#!/bin/bash
# One GPU batch of the MLA-leaf work on the 8xH100 box, from ~/ak (the ir-c-mla worktree rsynced without .git), under
# flock ~/.gpu.lock (run_box.sh launches it so).  Outputs to ~/mla_out/BATCH/, each log with run.sh's header.
#   check    calib_micro.py leaf --check on calls/check_calls.json: fa3_qv against the fp64 math path (check_call's rule)
#   measure  calib_micro.py leaf on calls/fa3_qv_calls.json (the 8 form-A rows, impl fa3_qv), then, in the same batch on
#            the same GPUs, calib_micro.py attention on calls/naive_calls.json (the paired naive arm: attention53's 8
#            whole-sequence cuDNN rows, the calls the table's rows at those keys came from)
# usage (box): cd ~/ak && bash proto/ir_study/ir_c/results/search/h100_calib/mla_leaf/box/box_batch.sh check|measure
set -u
B=$1
RL=proto/ir_study/ir_c/results/search/h100_calib/mla_leaf
O=$HOME/mla_out/$B
mkdir -p $O
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 AK_VERSION_FILE=$RL/box/version.txt
CM="torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.calib_micro"
run() { log=$1; shift; proto/ir_study/h100_anchor/run.sh $log "$@"; echo "exit: $?" >> $log; }
case $B in
  check)
    run $O/check.log timeout 1800 $CM leaf $O/check.json $RL/calls/check_calls.json --check ;;
  measure)
    run $O/fa3_qv.log timeout 1800 $CM leaf $O/fa3_qv.json $RL/calls/fa3_qv_calls.json
    run $O/naive.log timeout 1800 $CM attention $O/naive.json $RL/calls/naive_calls.json ;;
  *) echo "unknown batch $B"; exit 2 ;;
esac
date -u +%FT%TZ > $O/DONE
