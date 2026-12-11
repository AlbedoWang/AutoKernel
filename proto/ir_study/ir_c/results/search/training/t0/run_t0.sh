#!/bin/bash
# T0 box steps, driven from the Mac (rules: flock ~/.gpu.lock, NVLS on, the NVLS gate first in every batch, pull back
# after the batch, never stop the box, never touch other jobs; this driver is the only waiter): record
# STEP/box/BATCH.version.txt and BATCH.code.diff (HEAD, status, diff vs HEAD incl. untracked .py / .sh), rsync the
# worktree to ~/ak_t0 without .git, launch `bash SCRIPT ~/t0_out/BATCH` there under nohup flock, wait for DONE, pull
# ~/t0_out/BATCH back to STEP/box/out/BATCH.  usage: bash run_t0.sh HOST STEP_DIR BATCH SCRIPT [ARGS...]
# (STEP_DIR and SCRIPT repository-relative)
set -u
HOST=$1; STEP=$2; BATCH=$3; SCRIPT=$4; shift 4
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd $SRC || exit 1
mkdir -p $STEP/box/out
{ echo "date: $(date -u +%FT%TZ)"; echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "git status --short:"; git status --short
  echo "git diff --stat HEAD (tracked files):"; git diff --stat HEAD; } > $STEP/box/$BATCH.version.txt
{ git diff HEAD
  git ls-files --others --exclude-standard -- '*.py' '*.sh' | while read -r f; do git diff --no-index /dev/null "$f"; done
} > $STEP/box/$BATCH.code.diff
rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -i $HOME/.ssh/ak-h100" ./ ubuntu@$HOST:ak_t0/ || exit 1
$SSH "rm -rf ~/t0_out/$BATCH && mkdir -p ~/t0_out/$BATCH && date -u +LOCK_REQUEST_%FT%TZ > ~/t0_out/$BATCH/lock.txt && cd ~/ak_t0 && (AK_VERSION_FILE=$STEP/box/$BATCH.version.txt nohup flock \$HOME/.gpu.lock bash $SCRIPT \$HOME/t0_out/$BATCH $* > ~/t0_out/$BATCH/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) batch $BATCH launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/t0_out/$BATCH/DONE"; do sleep 60; done
rsync -a -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:t0_out/$BATCH $STEP/box/out/ || exit 1
echo "$(date -u +%T) batch $BATCH done, pulled back to $STEP/box/out/$BATCH"
cat $STEP/box/out/$BATCH/lock.txt
