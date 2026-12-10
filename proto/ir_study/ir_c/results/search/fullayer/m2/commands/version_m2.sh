#!/bin/bash
# record the local worktree version for M1 (before each sync); $1: the results subdirectory
cd /Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search
R=proto/ir_study/ir_c/results/search/fullayer/m2/${1:-.}
mkdir -p $R
MINE="proto/ir_study/ir_c/test_twostage.py proto/ir_study/ir_c/spatial.py proto/ir_study/ir_c/coarsen.py proto/ir_study/ir_c/milp.py"
NEW="$(ls proto/ir_study/ir_c/spatial_milp.py proto/ir_study/ir_c/results/search/fullayer/m2_*.py 2>/dev/null | tr "\n" " ")"
{
echo "date: $(date -u +%FT%TZ)"
echo "git rev-parse HEAD: $(git rev-parse HEAD)"
echo "branch: $(git rev-parse --abbrev-ref HEAD)"
echo "this task's changes vs HEAD (full diff: code.diff):"; git diff --stat HEAD -- $MINE
echo "this task's new files: $NEW, fullayer/m2/ (results)"
echo "not this task's: other agents' edits (experts.py, b_baseline.py, weights.py, lns.py) are untouched by M2"
echo "git status --short:"; git status --short
echo "sha256 (local):"; shasum -a 256 $MINE $NEW proto/ir_study/ir_c/lower.py proto/ir_study/ir_c/ir.py proto/ir_study/ir_c/experts.py proto/ir_study/ir_c/programs.py proto/ir_study/ir_c/weights.py proto/ir_study/common/cost.py proto/ir_study/ir_c/milp.py autokernel/price/leaf.py autokernel/price/leaf_tables.py autokernel/data/tables/h100/*.jsonl
} > $R/version.txt
{ git diff HEAD -- $MINE; for f in $NEW; do git diff --no-index /dev/null $f; done; } > $R/code.diff
exit 0
