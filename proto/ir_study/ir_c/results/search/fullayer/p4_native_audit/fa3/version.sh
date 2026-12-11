#!/bin/bash
# write DIR/version.txt and DIR/code.diff of the worktree: HEAD, status, the tracked diff vs HEAD and every untracked
# .py / .sh file as a new-file diff (the index is not touched).  usage: bash version.sh DIR   (from the worktree root)
D=$1
{ echo "date: $(date -u +%FT%TZ)"; echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "git status --short:"; git status --short
  echo "git diff --stat HEAD (tracked files):"; git diff --stat HEAD; } > $D/version.txt
{ git diff HEAD
  git ls-files --others --exclude-standard -- '*.py' '*.sh' | while read -r f; do git diff --no-index /dev/null "$f"; done
} > $D/code.diff
