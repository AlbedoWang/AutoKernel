#!/bin/bash
# record the worktree version (version.txt, code.diff: version.sh) and rsync it without .git to pro6000
# ~/aksolve/p2_fused/source (VERSION: the version.txt).  usage: bash sync.sh   (from anywhere inside the worktree)
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
D=proto/ir_study/ir_c/results/search/fullayer/p2_fused
bash $D/version.sh $D
ssh pro6000 'mkdir -p ~/aksolve/p2_fused/source ~/aksolve/p2_fused/out' || exit 1
rsync -a --delete --exclude .git --exclude __pycache__ ./ pro6000:aksolve/p2_fused/source/ || exit 1
scp -q $D/version.txt pro6000:aksolve/p2_fused/source/VERSION
