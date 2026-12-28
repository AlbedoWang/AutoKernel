#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd -P)
python3 "$suite/summarize.py"
if [[ -d fixed ]]; then
    (
        cd fixed
        for job in measurement single/measurement; do
            python3 "$suite/fixed/summary.py" "$job" >"$job/summary.txt"
        done
        python3 "$suite/fixed/compare.py" >comparisons.txt
    )
fi
if [[ -d blocks ]]; then
    (cd blocks && python3 "$suite/blocks/tables.py")
fi
