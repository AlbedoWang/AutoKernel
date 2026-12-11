#!/bin/bash
# M5 box step, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after the batch,
# never stop the box, never touch other jobs; NCCL defaults, NVLS on): record box/BATCH.version.txt and
# box/BATCH.code.diff (fa3/version.sh: HEAD, status, diff vs HEAD), rsync the worktree (code = HEAD 6bb7fc2) to ~/ak_m5
# without .git, launch `bash fullayer/m5_fa3/box/box_m5.sh ~/m5_out/BATCH` there under nohup flock, wait for DONE (this
# script is the one waiter), pull ~/m5_out/BATCH back to box/out/BATCH.  usage: bash run_box.sh HOST BATCH
set -u
HOST=$1; BATCH=$2
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
R=proto/ir_study/ir_c/results/search/fullayer/m5_fa3
cd $SRC || exit 1
mkdir -p $R/box/out
bash proto/ir_study/ir_c/results/search/fullayer/p4_native_audit/fa3/version.sh $R/box
mv $R/box/version.txt $R/box/$BATCH.version.txt; mv $R/box/code.diff $R/box/$BATCH.code.diff
rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -i $HOME/.ssh/ak-h100" ./ ubuntu@$HOST:ak_m5/ || exit 1
$SSH "rm -rf ~/m5_out/$BATCH && mkdir -p ~/m5_out/$BATCH && date -u +LOCK_REQUEST_%FT%TZ > ~/m5_out/$BATCH/lock.txt && cd ~/ak_m5 && (AK_VERSION_FILE=$R/box/$BATCH.version.txt nohup flock \$HOME/.gpu.lock bash $R/box/box_m5.sh \$HOME/m5_out/$BATCH > ~/m5_out/$BATCH/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) batch $BATCH launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/m5_out/$BATCH/DONE"; do sleep 60; done
rsync -a -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:m5_out/$BATCH $R/box/out/ || exit 1
echo "$(date -u +%T) batch $BATCH done, pulled back to $R/box/out/$BATCH"
cat $R/box/out/$BATCH/lock.txt
