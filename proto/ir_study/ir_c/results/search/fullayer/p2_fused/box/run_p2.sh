#!/bin/bash
# P1 / P2 box steps, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after every
# batch, never stop the box, never touch other jobs; NCCL defaults, NVLS on): record box/BATCH.version.txt and
# box/BATCH.code.diff (version.sh), rsync the worktree to ~/ak_p2 without .git (its own copy), launch box_p2.sh BATCH
# under nohup flock (queued behind any holder), wait for its DONE, pull ~/p2_out/BATCH back to box/out/BATCH.
# usage: [BOX_ENV="VAR=value ..."] bash run_p2.sh HOST BATCH MODE ITEM ...   (see box_p2.sh for MODE and ITEM)
set -u
HOST=$1; BATCH=$2; shift 2
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
R=proto/ir_study/ir_c/results/search/fullayer/p2_fused
cd $SRC || exit 1
mkdir -p $R/box/out
bash $R/version.sh $R/box
mv $R/box/version.txt $R/box/$BATCH.version.txt; mv $R/box/code.diff $R/box/$BATCH.code.diff
rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -i $HOME/.ssh/ak-h100" ./ ubuntu@$HOST:ak_p2/ || exit 1
$SSH "rm -rf ~/p2_out/$BATCH && mkdir -p ~/p2_out/$BATCH && date -u +LOCK_REQUEST_%FT%TZ > ~/p2_out/$BATCH/lock.txt && cd ~/ak_p2 && (AK_VERSION_FILE=$R/box/$BATCH.version.txt ${BOX_ENV:-} nohup flock \$HOME/.gpu.lock bash $R/box/box_p2.sh $BATCH $* > ~/p2_out/$BATCH/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) batch $BATCH launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/p2_out/$BATCH/DONE"; do sleep 30; done
rsync -a -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:p2_out/$BATCH $R/box/out/ || exit 1
echo "$(date -u +%T) batch $BATCH done, pulled back to $R/box/out/$BATCH"
cat $R/box/out/$BATCH/lock.txt
grep -h "^exit:" $R/box/out/$BATCH/*.log
