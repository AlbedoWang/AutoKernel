#!/bin/bash
# The MLA-leaf box steps, driven from the Mac (box rules: unset LD_LIBRARY_PATH, flock ~/.gpu.lock, pull back after
# every batch, never stop or terminate the box).  FA3 is already built on the box (env/box_init.log: FA3_OK).
#   1. record the worktree version (box/version.txt, box/code.diff) and rsync the worktree to ~/ak without .git
#   2. batch "check" (box_batch.sh under nohup flock ~/.gpu.lock), wait for its DONE, pull ~/mla_out back to box/out,
#      summarize; stop here when any check call fails its rule or raised
#   3. batch "measure", wait, pull back, summarize; stage the fa3_qv rows with tables.py staging (a separate file:
#      nothing is added to the table)
# usage: bash run_box.sh HOST [check|measure]...  (default: check measure)
set -u
HOST=$1; shift
BATCHES=${*:-check measure}
SSH="ssh -i $HOME/.ssh/ak-h100 -o ServerAliveInterval=60 ubuntu@$HOST"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
RL=proto/ir_study/ir_c/results/search/h100_calib/mla_leaf
cd $SRC || exit 1
{ echo "date: $(date -u +%FT%TZ)"; echo "git rev-parse HEAD: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "git status --short:"; git status --short
  echo "git diff --stat HEAD (tracked files):"; git diff --stat HEAD; } > $RL/box/version.txt
git diff HEAD > $RL/box/code.diff
rsync -a --delete --exclude .git --exclude __pycache__ -e "ssh -i $HOME/.ssh/ak-h100" ./ ubuntu@$HOST:ak/ || exit 1
for b in $BATCHES; do
  $SSH "cd ~/ak && mkdir -p ~/mla_out/$b && rm -f ~/mla_out/$b/DONE && (nohup flock \$HOME/.gpu.lock bash $RL/box/box_batch.sh $b > ~/mla_out/$b/batch.out 2>&1 < /dev/null &)" || exit 1
  echo "$(date -u +%T) batch $b started"
  until $SSH "test -f ~/mla_out/$b/DONE"; do sleep 30; done
  rsync -a -e "ssh -i $HOME/.ssh/ak-h100" ubuntu@$HOST:mla_out/ $RL/box/out/ || exit 1
  echo "$(date -u +%T) batch $b done, pulled back to $RL/box/out/$b"
  python3 -I $RL/box/summary.py $RL/box/out $b | tee $RL/box/out/$b/summary.log
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "stopped after batch $b (summary.py exit != 0)"; exit 1; }
  if [ $b = measure ]; then
    PYTHONPATH=. python3 -m proto.ir_study.h100_anchor.tables staging $RL/box/out/measure/fa3_qv.json \
      $RL/box/out/measure/fa3_qv_rows.jsonl | tee $RL/box/out/measure/staging.log
  fi
done
