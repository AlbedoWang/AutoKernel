#!/usr/bin/env bash
set -euo pipefail
(( $# <= 1 )) || { echo "Usage: bash search.sh [2|4|8|16]" >&2; exit 2; }
case ${1-8} in
    2|4) meshes=("$1") ;;
    16) meshes=(2x8) ;;
    8) meshes=(8 2x4 4x2) ;;
    *) echo "Usage: bash search.sh [2|4|8|16]" >&2; exit 2 ;;
esac
source "$(dirname "$0")/../../../common.sh"
for mesh in "${meshes[@]}"; do
    python -u -m proto.ir_study.h100_anchor.e2e "full-$mesh" --case C4 --mesh "$mesh" --search-only
done
python "$workload/prepare.py" "${meshes[@]}" >selection.log
sha256sum full-*/winner.json winner.json >frozen.sha256
