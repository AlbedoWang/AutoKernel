#!/usr/bin/env bash
# Invoke via training/eval.sh or lora/eval.sh in the completed run.
set -euo pipefail
source "$(dirname "$0")/../../../frozen.sh"
task=${workload##*/}
here=${workload%/*}
engine=${1:?expected ak, ap or tt}
[[ $# == 1 && $task =~ ^(training|lora)$ ]]
[[ $engine =~ ^(ak|ap|tt)$ || ( $task == training && $engine =~ ^(ap_fixed|ap_replay|tt_replay|serial|late)$ ) ]]
winner=search/winner.json
source "$experiments/llama3/launch.sh"
cp "$run/$winner" "$run/search/case.pkl.gz" "$here"/scale/*.py .
case "$engine" in
    ap_fixed) cp "$run/search/placement.json" . ;;
    ap_replay|tt_replay|serial|late) cp "$workload/ablation/direct.py" . ;;
esac
if [[ $engine == tt ]]; then
    cp -R "$run/src" src
    if [[ $task == lora ]]; then
        cp "$workload/seven.py" .
        patch -s --batch --forward --fuzz=0 -d src -p1 < "$workload/seven.patch"
    fi
    if [[ $mesh == 2x8 ]]; then
        patch -s --batch --forward --fuzz=0 -d src -p1 < "$here/never.patch"
    fi
fi
python "$here/rotary.py"
sha256sum *.py case.pkl.gz c8-rotary.pt
if [[ $task == training ]]; then
    test -d "$run/inputs/tt-raw"
    ln -s "$run/inputs/tt-raw" tt-raw
fi
mkdir layers
cd layers
cp ../{case.pkl.gz,winner.json} .
"${torchrun[@]}" ../evaluate.py "$task" "$engine"
