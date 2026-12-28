#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
source "$experiments/inference.sh"
inference_devices "$run/search/winner.json"
python -u -m proto.ir_study.h100_anchor.native_baselines.export rotary.pt --case C7 --seq 66048
"${launch[@]}" -m proto.ir_study.h100_anchor.execute results.jsonl "$run/search/winner.json" --rotary rotary.pt
