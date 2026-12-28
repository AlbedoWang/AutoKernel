#!/usr/bin/env bash
# Each arm starts from the same CPU freeze and the same input files.
source "$(dirname "$0")/../../../frozen.sh"
engine=${1:?expected ak, ap or tt}
[[ $# == 1 && $engine =~ ^(ak|ap|tt)$ ]]
winner=full8.json
source "$experiments/llama3/launch.sh"
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCHFT_LIGHTHOUSE=http://localhost:29510
cp "$experiments"/llama3/training/*.py .
ln -s "$run"/inputs/{data.json,tokenizer.json} .
python -u data.py
sha256sum data.json tokenizer.json weights.pt tokens.pt rotary.pt
if [[ $engine == tt ]]; then
    python -u tt_export.py
    export MODULE=tt_time
    for CONFIG in eight_tp eight_async; do
        export CONFIG
        "${torchrun[@]}" --role rank --tee 3 -m torchtitan.train --module "$MODULE" --config "$CONFIG" >"$CONFIG.log" 2>&1
    done
else
    mkdir step
    cd step
    cp "$run"/{case.pkl.gz,full8.json,exterior.pkl.gz} .
    driver=$run/src/proto/ir_study/h100_anchor/full_step
    # AP creates placement.json during verification. Its timer reuses that placement.
    if [[ $engine == ap ]]; then
        "${torchrun[@]}" "$driver/benchmark.py" "$engine" verify
    else
        echo "AK_FA3_DETERMINISTIC=${AK_FA3_DETERMINISTIC:-0}"
    fi
    "${torchrun[@]}" "$driver/benchmark.py" "$engine" time | tee time.log
    if [[ $engine == ak ]]; then
        "${torchrun[@]}" "$driver/benchmark.py" "$engine" verify
    fi
    # Only global rank zero saves the gathered exterior gradients used by reference.py.
    if [[ $engine == ak && ( $mesh != 2x8 || $NODE_RANK == 0 ) ]]; then
        python -m torch.distributed.run --standalone --nproc_per_node="$workers" "$driver/reference.py" ak
    fi
fi
