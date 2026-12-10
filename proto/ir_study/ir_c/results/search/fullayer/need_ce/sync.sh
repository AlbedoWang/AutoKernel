#!/bin/bash
# two source trees on pro6000: ~/aksolve/need_ce/old/source = git HEAD (archive; the old CE order) plus this directory's
# scripts, ~/aksolve/need_ce/new/source = the worktree (cost.py's need order); each with a VERSION record.
# usage: bash sync.sh
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
D=proto/ir_study/ir_c/results/search/fullayer/need_ce
{ echo "date: $(date -u +%FT%TZ)"; echo "git rev-parse HEAD: $(git rev-parse HEAD)"; echo "git status --short:"
  git status --short; echo "git diff --stat HEAD:"; git diff --stat HEAD; } > $D/version.txt
git diff HEAD > $D/code.diff
ssh pro6000 'rm -rf ~/aksolve/need_ce/old/source && mkdir -p ~/aksolve/need_ce/old/source ~/aksolve/need_ce/new/source ~/aksolve/need_ce/out' || exit 1
git archive HEAD | ssh pro6000 'tar -x -C ~/aksolve/need_ce/old/source' || exit 1
rsync -a $D/ pro6000:aksolve/need_ce/old/source/$D/ || exit 1
{ echo "old tree: git archive $(git rev-parse HEAD) (HEAD, unmodified) + $D/*"; } | ssh pro6000 'cat > ~/aksolve/need_ce/old/source/VERSION'
rsync -a --delete --exclude .git --exclude __pycache__ ./ pro6000:aksolve/need_ce/new/source/ || exit 1
scp -q $D/version.txt pro6000:aksolve/need_ce/new/source/VERSION
