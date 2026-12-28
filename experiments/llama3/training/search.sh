#!/usr/bin/env bash
set -euo pipefail
(( $# <= 1 )) || exit 2
model=$(basename "$(cd "$(dirname "$0")/.." && pwd -P)")
case "$model:${1-}" in
    1b:|1b:2) mesh=2 ;;
    3b:|3b:4) mesh=4 ;;
    8b:|8b:8) mesh=8 ;;
    8b:16) mesh=2x8 ;;
    *) echo 'Expected 1B/2, 3B/4, 8B/8 or 8B/16.' >&2; exit 2 ;;
esac
source "$(dirname "$0")/../../../common.sh"
driver=src/proto/ir_study/h100_anchor/full_step
python -u "$driver/decoder.py" "$mesh" >decoder.log 2>&1
python -u "$driver/full_graph.py" "$mesh" >full-graph.log 2>&1
for stage in ends compose prepare; do
    python -u "$driver/$stage.py" >"$stage.log" 2>&1
done
sha256sum full8.json case.pkl.gz full_graph.pkl.gz ends.json training-plan.json.gz exterior.pkl.gz >frozen.sha256
