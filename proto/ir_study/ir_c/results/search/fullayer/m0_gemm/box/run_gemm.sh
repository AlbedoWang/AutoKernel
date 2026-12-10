#!/bin/bash
# The M0 GEMM table fill, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after the
# batch, never stop the box, never touch other jobs): record box/version.txt and box/code.diff, rsync the worktree to
# ~/ak without .git, launch box_gemm.sh under nohup flock (it queues behind any holder of the lock), wait for its DONE,
# pull ~/m0_out back to box/out, append the measured rows with tables.py gemm (append-only).
# usage: bash run_gemm.sh HOST
set -u
HOST=$1
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
B=proto/ir_study/ir_c/results/search/fullayer/m0_gemm/box
cd $SRC || exit 1
{ echo "date: $(date -u +%FT%TZ)"; echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "git status --short:"; git status --short
  echo "git diff --stat HEAD (tracked files):"; git diff --stat HEAD; } > $B/version.txt
git diff HEAD > $B/code.diff
rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -i $HOME/.ssh/ak-h100" ./ ubuntu@$HOST:ak/ || exit 1
$SSH "rm -rf ~/m0_out && mkdir -p ~/m0_out && date -u +LOCK_REQUEST_%FT%TZ > ~/m0_out/lock.txt && cd ~/ak && (nohup flock \$HOME/.gpu.lock bash $B/box_gemm.sh > ~/m0_out/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/m0_out/DONE"; do sleep 60; done
rsync -a -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:m0_out/ $B/out/ || exit 1
echo "$(date -u +%T) done, pulled back to $B/out"
cat $B/out/lock.txt
tail -3 $B/out/gemm.log
PYTHONPATH=. python3 -m proto.ir_study.h100_anchor.tables gemm $B/out/gemm.json | tee $B/out/tables_append.log
