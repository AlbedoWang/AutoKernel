#!/bin/bash
# C5's 23 experts re-priced by S1 with the measured fa3_qv rows, on pro6000 only (no GPU): b_baseline.py C5 (every 1/N
# start combination, fused, best per program) in the tree with the committed tables (BEFORE) and in a scratch copy of it
# whose autokernel/data/tables/h100/leaf_measured.jsonl has the staged rows ROWS appended (AFTER; not a git worktree),
# then expert_impls.py in the AFTER copy.  No table of any git worktree is touched.
# usage (pro6000): bash run_reprice.sh ROWS.jsonl   (the tree: ~/aksolve/ir-c-mla/new/source, synced from the worktree)
set -u
ROWS=$1
B=~/aksolve/ir-c-mla
PY="/home/kaijian/ak_solve_env/bin/python -P"
X=proto/ir_study/ir_c/results/search/step3
RL=proto/ir_study/ir_c/results/search/h100_calib/mla_leaf
H="bash $B/new/source/$RL/regression/header.sh"
O=$B/reprice_out
mkdir -p $O $B/reprice/source
rsync -a --delete $B/new/source/ $B/reprice/source/ || exit 1
T=$B/reprice/source/autokernel/data/tables/h100/leaf_measured.jsonl
cat $ROWS >> $T
echo "scratch copy of new/source; leaf_measured.jsonl + $(wc -l < $ROWS) rows of $ROWS" >> $B/reprice/source/TREE_VERSION
{ echo "appended rows:"; cat $ROWS; echo "table lines: before $(wc -l < $B/new/source/autokernel/data/tables/h100/leaf_measured.jsonl), after $(wc -l < $T)"; } > $O/table_change.txt
cd $B/new/source && $H $O/b_baseline_before.log timeout 1800 $PY $X/b_baseline.py $O/b_baseline_before.json - 8 C5
cd $B/reprice/source && $H $O/b_baseline_after.log timeout 1800 $PY $X/b_baseline.py $O/b_baseline_after.json - 8 C5
cd $B/reprice/source && $H $O/expert_impls.log timeout 1800 $PY $RL/reprice/expert_impls.py $O/b_baseline_before.json $O/b_baseline_after.json
date -Is > $O/DONE
