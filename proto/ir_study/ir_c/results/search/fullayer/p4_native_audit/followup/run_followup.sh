#!/bin/bash
# P4 follow-up box batch, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after the
# batch, never
# stop the box, never touch other jobs; NCCL defaults apart from what each step states, NVLS on): record
# followup/box/version.txt and followup/box/code.diff, put the snapshot (git archive HEAD + this task's own files) in
# ~/ak_p4f, launch followup/box_followup.sh under nohup flock (queued behind any holder), wait for its DONE, pull
# ~/p4f_out back to followup/box/out (the sqlite exports too; the nsys reports stay on the box).
# usage: bash run_followup.sh HOST
set -u
HOST=$1
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
R=proto/ir_study/ir_c/results/search/fullayer
cd $SRC || exit 1
mkdir -p $R/p4_native_audit/followup/box/out
# the snapshot: committed HEAD plus this task's own changes only (the worktree also holds another agent's uncommitted
# FA3 work in execute.py / lib.py / dispatch.py / cost.py, which this batch must not run)
MINE="proto/ir_study/h100_anchor/nsys_split.py proto/ir_study/ir_c/results/search/twostage/export_plans.py
      $R/p4_native_audit/followup"
V=$R/p4_native_audit/followup/box
{ echo "date: $(date -u +%FT%TZ)"; echo "snapshot: git archive $(git rev-parse HEAD) + this task's files: $MINE"
  echo "git status --short (worktree; only the files above are in the snapshot):"; git status --short
  echo "git diff --stat HEAD of this task's tracked files:"; git diff --stat HEAD -- $MINE; } > $V/version.txt
{ git diff HEAD -- $MINE
  git ls-files --others --exclude-standard -- $R/p4_native_audit/followup | grep -E '\.(py|sh)$' |
    while read -r f; do git diff --no-index /dev/null "$f"; done; } > $V/code.diff
$SSH "rm -rf ~/ak_p4f && mkdir -p ~/ak_p4f" || exit 1
git archive HEAD | $SSH "tar -x -C ~/ak_p4f" || exit 1
for f in $MINE; do
  rsync -a --exclude __pycache__ --exclude box -e "ssh -i $HOME/.ssh/ak-h100" $f ubuntu@$HOST:ak_p4f/$(dirname $f)/ || exit 1
done
$SSH "rm -rf ~/p4f_out && mkdir -p ~/p4f_out && date -u +LOCK_REQUEST_%FT%TZ > ~/p4f_out/lock.txt && cd ~/ak_p4f && (AK_VERSION_FILE=$R/p4_native_audit/followup/box/version.txt nohup flock \$HOME/.gpu.lock bash $R/p4_native_audit/followup/box_followup.sh > ~/p4f_out/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) P4 follow-up batch launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/p4f_out/DONE"; do sleep 60; done
rsync -a --exclude '*.nsys-rep' -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:p4f_out/ \
  $R/p4_native_audit/followup/box/out/ || exit 1
echo "$(date -u +%T) P4 follow-up batch done, pulled back to $R/p4_native_audit/followup/box/out"
cat $R/p4_native_audit/followup/box/out/lock.txt
grep -h "^exit:" $R/p4_native_audit/followup/box/out/*.log | sort | uniq -c
