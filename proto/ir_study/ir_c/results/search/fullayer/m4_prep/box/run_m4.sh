#!/bin/bash
# M4-prep box steps, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after every
# batch, never stop the box, never touch other jobs): record box/version.txt and box/code.diff, rsync the worktree to
# ~/ak_m4 without .git (its own copy: ~/ak is other jobs' sync target), launch box_m4.sh BATCH PLANS under nohup flock
# (queued behind any holder), wait for its DONE, pull ~/m4_out/BATCH back to box/out/BATCH.
# usage: [R=RESULTS_DIR] [BOX_ENV="VAR=value ..."] bash run_m4.sh HOST BATCH PLAN.json ...   (plan paths and R
#        repository-relative; R: where version.txt, code.diff and out/BATCH go, default fullayer/m4_prep/box;
#        BOX_ENV: environment for the batch on the box, recorded by run.sh's header)
set -u
HOST=$1; BATCH=$2; shift 2
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
B=proto/ir_study/ir_c/results/search/fullayer/m4_prep
R=${R:-$B/box}
cd $SRC || exit 1
mkdir -p $R
{ echo "date: $(date -u +%FT%TZ)"; echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "git status --short:"; git status --short
  echo "git diff --stat HEAD (tracked files):"; git diff --stat HEAD; } > $R/version.txt
git diff HEAD > $R/code.diff
rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -i $HOME/.ssh/ak-h100" ./ ubuntu@$HOST:ak_m4/ || exit 1
$SSH "rm -rf ~/m4_out/$BATCH && mkdir -p ~/m4_out/$BATCH && date -u +LOCK_REQUEST_%FT%TZ > ~/m4_out/$BATCH/lock.txt && cd ~/ak_m4 && (AK_VERSION_FILE=$R/version.txt ${BOX_ENV:-} nohup flock \$HOME/.gpu.lock bash $B/box/box_m4.sh $BATCH $* > ~/m4_out/$BATCH/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) batch $BATCH launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/m4_out/$BATCH/DONE"; do sleep 30; done
mkdir -p $R/out
rsync -a -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:m4_out/$BATCH $R/out/ || exit 1
echo "$(date -u +%T) batch $BATCH done, pulled back to $R/out/$BATCH"
cat $R/out/$BATCH/lock.txt
grep -h "^exit:" $R/out/$BATCH/*.log
