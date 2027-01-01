#!/usr/bin/env bash
set -euo pipefail
workload=$(cd "$(dirname "$0")" && pwd -P)
source "$workload/../../../inference.sh"
inference_baselines search/winner.json
python -u "$workload/cache.py" >cache.log 2>&1
sha256sum cache.pt >>rotary.sha256
PYTHONPATH="$workload/autoparallel:$PYTHONPATH" run_baseline ap "$workload/ap_time.py" ap
run_baseline mg "$workload/mcore.py" mg native
exit "$status"
