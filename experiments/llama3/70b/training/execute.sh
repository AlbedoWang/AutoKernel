#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
ln -s "$run/inputs/tt-raw" tt-raw
source "$workload/../four.sh"
"${launch[@]}" ../native_four.py . ak
