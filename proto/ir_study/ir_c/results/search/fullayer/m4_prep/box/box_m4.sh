#!/bin/bash
# One M4-prep GPU batch on the 8xH100 box, from ~/ak_m4 (the ir-c-search worktree rsynced without .git), launched by
# run_m4.sh under nohup flock ~/.gpu.lock: h100_anchor/execute.py on each plan JSON given, one torchrun per plan (a
# failing plan does not stop the others), default timing protocol (--replays 20 --trials 7: h100_anchor/NOTES.md
# Environment), correctness against the single-GPU reference; logs with run.sh's header.
# usage (box): bash box_m4.sh BATCH PLAN.json ...
set -u
BATCH=$1; shift
O=$HOME/m4_out/$BATCH
B=proto/ir_study/ir_c/results/search/fullayer/m4_prep
mkdir -p $O
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 AK_VERSION_FILE=${AK_VERSION_FILE:-$B/box/version.txt}
for p in "$@"; do
  n=$(basename $p .json)
  proto/ir_study/h100_anchor/run.sh $O/$n.log timeout 3600 torchrun --nproc_per_node=8 \
    -m proto.ir_study.h100_anchor.execute $O/timing.jsonl $p
  echo "exit: $?" >> $O/$n.log
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> $O/$n.log
done
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
