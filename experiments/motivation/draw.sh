#!/usr/bin/env bash
# Run in the results directory with a Matplotlib environment active.
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd -P)
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
for name in fixed blocks; do
    if [[ -d $name ]]; then
        (cd "$name" && python3 "$suite/$name/figure.py")
    fi
done
if [[ -d trace ]]; then
    mkdir -p figures
    (cd figures && python3 "$suite/figures/figure.py" >points.txt)
fi
