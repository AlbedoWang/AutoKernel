#!/usr/bin/env bash
set -euo pipefail
workload=$(cd "$(dirname "$0")" && pwd -P)
source "$workload/../../../inference.sh"
inference_baselines winner.json
run_baseline ap "$workload/baselines/ap_run.py" ap
for mode in tp_sp async_tp allgather ulysses; do
    run_baseline "$mode" "$workload/baselines/titan_swa.py" "$mode/results.jsonl" rotary.pt \
        --mode "$mode" --attn varlen_default --action time
done
exit "$status"
