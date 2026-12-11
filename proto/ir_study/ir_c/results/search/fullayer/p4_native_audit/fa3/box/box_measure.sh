#!/bin/bash
# FA3 step 3, one GPU batch on the 8xH100 box from ~/ak_fa3 (run_fa3.sh: under nohup flock ~/.gpu.lock), ak_env with
# TorchTitan's FA3 binary (install_fa3.sh).  calib_micro.py attention (the existing calib tool: each call's q / k / v in
# the op's storage layout at the key's local shapes, runtime/lib.attention_fwd4 with the call's implementation, median
# of 5 trials of a CUDA graph of reps calls) on the calls files of prepare_calls.py:
#   sample  fa3_sample.json (160 FA3 calls: the cost estimate) then cudnn_sample.json (the same calls, cuDNN: the paired
#           arm, same box and batch)
#   full    fa3_calls.json (every FA3-capable call of the C4 / C6 spaces on 8 and 2x4)
# then h100_anchor/tables.py staging of the measured rows (a separate file; nothing is added to the table here).
# usage (box): bash box_measure.sh OUT_DIR CALLS_DIR sample|full
set -u
O=$1; C=$2; MODE=$3
mkdir -p $O
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONDONTWRITEBYTECODE=1
run() { log=$1; shift; proto/ir_study/h100_anchor/run.sh $log "$@" > /dev/null; echo "exit: $?" >> $log; }
CM="torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.calib_micro attention"
case $MODE in
  sample)
    run $O/fa3_sample.log timeout 3600 $CM $O/fa3_sample.json $C/fa3_sample.json
    run $O/cudnn_sample.log timeout 3600 $CM $O/cudnn_sample.json $C/cudnn_sample.json
    run $O/staging_sample.log python -m proto.ir_study.h100_anchor.tables staging $O/fa3_sample.json $O/fa3_sample_rows.jsonl ;;
  full)
    run $O/fa3_full.log timeout 5400 $CM $O/fa3_full.json $C/fa3_calls.json
    run $O/staging_full.log python -m proto.ir_study.h100_anchor.tables staging $O/fa3_full.json $O/fa3_rows.jsonl ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
