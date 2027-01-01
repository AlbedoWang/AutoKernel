# Derive the training launch and network from the frozen plan.
mesh=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["mesh"])' "$winner")
case "$mesh" in
    2|4|8) workers=$mesh; launch=(--standalone) ;;
    2x8)
        : "${NCCL_SOCKET_IFNAME:?select the socket interface on this EFA node}"
        workers=8
        launch=(--nnodes=2 --node_rank="${NODE_RANK:?}" --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:?}")
        ;;
    *) echo "Unexpected training mesh $mesh" >&2; exit 1 ;;
esac
sha256sum "$winner"
mkdir -p eval
mkdir eval/"$engine"
exec >"eval/$engine.log" 2>&1
trap 'rc=$?; date -u; echo "$rc" >"$run/eval/$engine.exit"' EXIT
date -u
cp "$examples_dir/env.sh" "eval/$engine/"
cd "eval/$engine"
source ./env.sh
if [[ $engine == ap ]]; then cp "$examples_dir/graph_trainer.py" .; fi
CUDA_VISIBLE_DEVICES=$(seq -s, 0 "$((workers-1))")
export PYTHONPATH="$PWD/src:$run/src:$PWD:$run/inputs/deps:$run/inputs/titan:$run/inputs/ap:$PYTHONPATH"
if [[ $mesh == 2x8 ]]; then
    export FI_PROVIDER=efa NCCL_DEBUG=INFO NCCL_DEBUG_FILE="$PWD/net.%h.%p"
    export LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$LD_LIBRARY_PATH"
fi
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
python -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.nccl.version())'
torchrun=(python -u -m torch.distributed.run "${launch[@]}" --nproc_per_node="$workers")
