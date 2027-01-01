#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
source "$examples_dir/inference.sh"
inference_devices "$run/winner.json"
python -u -m baselines.export rotary.pt --case llama_prefill --seq 32768
"${launch[@]}" -m examples.execute results.jsonl "$run/winner.json" --rotary rotary.pt
