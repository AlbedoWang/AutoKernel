#!/bin/bash
# P4 box batch, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after the batch, never
# stop the box, never touch other jobs; NCCL defaults apart from what each step states, NVLS on): record
# box/version.txt and box/code.diff (p2_fused/version.sh), rsync the worktree to ~/ak_p4 without .git (its own copy),
# launch box_p4.sh under nohup flock (queued behind any holder), wait for its DONE, pull ~/p4_out back to box/out
# (without the nsys reports and sqlite files, which stay on the box).
# usage: bash run_p4.sh HOST
set -u
HOST=$1
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
R=proto/ir_study/ir_c/results/search/fullayer
cd $SRC || exit 1
mkdir -p $R/p4_native_audit/box/out
bash $R/p2_fused/version.sh $R/p4_native_audit/box
rsync -a --delete --exclude .git --exclude __pycache__ --exclude native_baselines/out -e "ssh -i $HOME/.ssh/ak-h100" \
  ./ ubuntu@$HOST:ak_p4/ || exit 1
$SSH "rm -rf ~/p4_out && mkdir -p ~/p4_out && date -u +LOCK_REQUEST_%FT%TZ > ~/p4_out/lock.txt && cd ~/ak_p4 && (AK_VERSION_FILE=$R/p4_native_audit/box/version.txt nohup flock \$HOME/.gpu.lock bash $R/p4_native_audit/box_p4.sh > ~/p4_out/batch.out 2>&1 < /dev/null &)" || exit 1
echo "$(date -u +%T) P4 batch launched (queued on ~/.gpu.lock)"
until $SSH "test -f ~/p4_out/DONE"; do sleep 60; done
rsync -a --exclude '*.nsys-rep' --exclude '*.sqlite' -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:p4_out/ \
  $R/p4_native_audit/box/out/ || exit 1
echo "$(date -u +%T) P4 batch done, pulled back to $R/p4_native_audit/box/out"
cat $R/p4_native_audit/box/out/lock.txt
grep -h "^exit:" $R/p4_native_audit/box/out/*.log | sort | uniq -c
