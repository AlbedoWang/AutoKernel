#!/bin/bash
# FA3 box steps, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after every batch,
# never stop the box, never touch other jobs; NCCL defaults, NVLS on): record box/BATCH.version.txt and
# box/BATCH.code.diff (../version.sh), rsync the worktree to ~/ak_fa3 without .git (its own copy), launch
# `bash SCRIPT ~/fa3_out/BATCH ARGS...` from ~/ak_fa3 under nohup flock (queued behind any holder), wait for its DONE,
# pull ~/fa3_out/BATCH back to box/out/BATCH.  SCRIPT: repository-relative.
# usage: bash run_fa3.sh HOST BATCH SCRIPT [ARGS...]
set -u
HOST=$1; BATCH=$2; SCRIPT=$3; shift 3
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
R=proto/ir_study/ir_c/results/search/fullayer/p4_native_audit/fa3
cd $SRC || exit 1
mkdir -p $R/box/out
bash $R/version.sh $R/box
mv $R/box/version.txt $R/box/$BATCH.version.txt; mv $R/box/code.diff $R/box/$BATCH.code.diff
rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -i $HOME/.ssh/ak-h100" ./ ubuntu@$HOST:ak_fa3/ || exit 1
$SSH "rm -rf ~/fa3_out/$BATCH && mkdir -p ~/fa3_out/$BATCH && date -u +LOCK_REQUEST_%FT%TZ > ~/fa3_out/$BATCH/lock.txt && cd ~/ak_fa3 && (AK_VERSION_FILE=$R/box/$BATCH.version.txt nohup flock \$HOME/.gpu.lock bash $SCRIPT \$HOME/fa3_out/$BATCH $* > ~/fa3_out/$BATCH/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) batch $BATCH launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/fa3_out/$BATCH/DONE"; do sleep 30; done
rsync -a -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:fa3_out/$BATCH $R/box/out/ || exit 1
echo "$(date -u +%T) batch $BATCH done, pulled back to $R/box/out/$BATCH"
cat $R/box/out/$BATCH/lock.txt
