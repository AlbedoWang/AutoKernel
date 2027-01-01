#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
source "$examples_dir/inference.sh"
inference_devices "$run/search/winner.json"
python -u -m baselines.export rotary.pt --case deepseek_v3_decode --seq 66048
"${launch[@]}" -m examples.execute results.jsonl "$run/search/winner.json" --rotary rotary.pt
