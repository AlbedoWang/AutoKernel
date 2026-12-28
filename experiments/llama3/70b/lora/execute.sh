#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
ln -s "$run/inputs/titan" titan
source "$workload/../four.sh"
"${launch[@]}" ../four_measure.py . ak
