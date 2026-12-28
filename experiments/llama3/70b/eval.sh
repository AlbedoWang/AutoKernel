#!/usr/bin/env bash
# Invoke via training/eval.sh or lora/eval.sh in the completed run.
set -euo pipefail
workload=$(cd "$(dirname "$0")" && pwd -P)
task=${workload##*/}
here=${workload%/*}
engine=${1:?expected ak, ap or tt}
[[ $# == 1 && $task =~ ^(training|lora)$ && $engine =~ ^(ak|ap|tt)$ ]]
run=$PWD
out=$run/eval
mkdir -p "$out"
mkdir "$out/$engine"
exec >"$out/$engine.log" 2>&1
trap 'rc=$?; date -u; echo "$rc" >"$out/$engine.exit"' EXIT
date -u
echo "$task $engine"
sha256sum --quiet -c frozen.sha256
if [[ -d metered ]]; then
    # 2/4 GPU comparison kit
    test "$(cat search.exit)" = 0
    tree=metered
    winner=winner.json
elif [[ -d physical ]]; then
    # 2 x 8 GPU EFA solve
    test "$(cat joint.exit)" = 0
    sha256sum --quiet -c inputs.sha256
    tree=physical
    winner=winner.json
else
    # 8 GPU experiments search
    test "$(cat run.exit)" = 0
    sha256sum --quiet -c inputs.sha256
    tree=src
    winner=search/winner.json
fi
mesh=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["mesh"])' "$winner")
case "$tree:$mesh" in
    metered:2|metered:4|src:8)
        workers=$mesh
        launch=(--standalone)
        ;;
    physical:2x8)
        : "${NCCL_SOCKET_IFNAME:?select the socket interface on this EFA node}"
        python - "$tree/proto/ir_study/common/efa.jsonl" <<'PY'
import json
import sys
with open(sys.argv[1]) as table:
    groups = {row["group"].split("/")[0] for row in map(json.loads, table) if row["prim"] == "p2p"}
if not {"partial", "value", "parameter"} <= groups:
    raise ValueError("expected the P2P-enabled EFA profile")
PY
        workers=8
        launch=(--nnodes=2 --node_rank="${NODE_RANK:?}" --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:?}")
        cp ../runtime/{decoder,mesh}.py "$out/$engine/"
        ;;
    *) echo "unexpected source/mesh $tree:$mesh" >&2; exit 1;;
esac
sha256sum "$winner"
cp "$winner" "$out/$engine/"
cp -RL "$tree" "$out/$engine/src"
cp -L "$here"/scale/*.py "$here/../../env.sh" "$out/$engine/"
if [[ $tree != src ]]; then cp case.pkl.gz "$out/$engine/"; fi
cd "$out/$engine"
patch -s --batch --forward --fuzz=0 -p1 < "$here/scale.patch"
if [[ $tree == src ]]; then
    patch -s --batch --forward --fuzz=0 -d src -p1 < "$here/meter-training.patch"
fi
if [[ $engine == tt ]]; then
    if [[ $task == lora ]]; then
        cp "$workload/seven.py" .
        patch -s --batch --forward --fuzz=0 -d src -p1 < "$workload/seven.patch"
    fi
    if [[ $mesh == 2x8 ]]; then
        patch -s --batch --forward --fuzz=0 -d src -p1 < "$here/never.patch"
    fi
fi
source ./env.sh
CUDA_VISIBLE_DEVICES=$(seq -s, 0 "$((workers-1))")
export PYTHONPATH="$PWD:$run/inputs/deps:$run/inputs/titan:$run/inputs/ap:$PYTHONPATH"
if [[ $mesh == 2x8 ]]; then
    export FI_PROVIDER=efa NCCL_DEBUG=INFO
    export NCCL_DEBUG_FILE="$PWD/net.%h.%p"
    export LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$LD_LIBRARY_PATH"
fi
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
python -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.nccl.version())'
if [[ $tree == src ]]; then CUDA_VISIBLE_DEVICES="" python "$workload/trace.py"; fi
python "$here/rotary.py"
sha256sum *.py case.pkl.gz c8-rotary.pt
if [[ $task == training ]]; then
    test -d "$run/inputs/tt-raw"
    ln -s "$run/inputs/tt-raw" tt-raw
fi
mkdir layers
cd layers
cp ../{case.pkl.gz,winner.json} .
python -u -m torch.distributed.run "${launch[@]}" --nproc_per_node="$workers" ../evaluate.py "$task" "$engine"
