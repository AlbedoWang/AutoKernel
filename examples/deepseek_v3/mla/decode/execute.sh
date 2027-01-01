#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
python -u -m baselines.export rotary.pt --case deepseek_v3_decode --seq 8192
"${launch[@]}" -m examples.execute results.jsonl "$run/search/winner.json" --rotary rotary.pt
