#!/bin/bash
# M4 final batch (not run yet): the plan JSONs run_twostage.py wrote for one case x mesh -- a the searched #1, b the
# static SPMD baseline (default G'), c the expert best (M0c strict #1), d the best 2-D expert -- in ONE batch on the
# H100 box's 8 GPUs (fullayer/m4_prep/box/run_m4.sh: rsync without .git, nohup flock ~/.gpu.lock, unset LD_LIBRARY_PATH,
# one torchrun per plan running h100_anchor/execute.py's check against the fp32 reference and its timing, 20 replays x
# 7 trials; pulled back), then m4_summary.py on the batch.
# usage: bash m4_final.sh HOST OUT_DIR [unfused|fused]   (OUT_DIR: run_twostage.py's, repository-relative, e.g.
#        twostage/out_C4_2x4; the third argument picks the *_unfused.json / *_fused.json records of a run with
#        --emit-fused; without it, the default records)
set -u
HOST=$1; OUT=$2; KIND=${3:-}
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
T=proto/ir_study/ir_c/results/search/twostage
cd $SRC || exit 1
if [ -n "$KIND" ]; then
  PLANS=$(ls $OUT/*_[abcd]_*_$KIND.json | sort)
  TAG=$(basename $(ls $OUT/*_a_searched_1_$KIND.json) _a_searched_1_$KIND.json)_$KIND
else
  PLANS=$(ls $OUT/*_[abcd]_*.json | sort)
  TAG=$(basename $(ls $OUT/*_a_searched_1.json) _a_searched_1.json)
fi
R=$T/m4 bash proto/ir_study/ir_c/results/search/fullayer/m4_prep/box/run_m4.sh $HOST final_$TAG $PLANS || exit 1
python3 $T/m4_summary.py $T/m4/out/final_$TAG $PLANS | tee $T/m4/out/final_$TAG/summary.log
