#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
source "$experiments/inference.sh"
inference_devices "$run/winner.json"
python -u -m proto.ir_study.h100_anchor.native_baselines.export rotary.pt --case C4 --seq 32768
"${launch[@]}" -m proto.ir_study.h100_anchor.execute results.jsonl "$run/winner.json" --rotary rotary.pt
