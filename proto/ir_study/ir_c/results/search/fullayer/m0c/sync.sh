#!/bin/bash
# record the local worktree version (VERSION, version.txt, code.diff: tracked changes + this task's new files) and rsync
# the worktree without .git to pro6000 ~/aksolve/ir-c-search-m0c/source.  usage: bash sync.sh
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
D=proto/ir_study/ir_c/results/search/fullayer/m0c
{ echo "date: $(date -u +%FT%TZ)"; echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "git status --short:"; git status --short
  echo "git diff --stat HEAD (tracked files):"; git diff --stat HEAD; } > $D/version.txt
git diff HEAD > $D/code.diff
ssh pro6000 'mkdir -p ~/aksolve/ir-c-search-m0c/source ~/aksolve/ir-c-search-m0c/out' || exit 1
rsync -a --delete --exclude .git --exclude __pycache__ ./ pro6000:aksolve/ir-c-search-m0c/source/ || exit 1
scp -q $D/version.txt pro6000:aksolve/ir-c-search-m0c/source/VERSION
