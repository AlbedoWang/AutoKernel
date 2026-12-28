#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
patch -s --batch --fuzz=0 -p1 -d src < "$workload/meter.patch"
python -u -m proto.ir_study.h100_anchor.native_baselines.export rotary.pt --case C7 --seq 8192
"${launch[@]}" -m proto.ir_study.h100_anchor.execute results.jsonl "$run/search/winner.json" --rotary rotary.pt
