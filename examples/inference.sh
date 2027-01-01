# Derive the workers and host layout from the frozen inference plan.
inference_devices() {
    local mesh
    mesh=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["mesh"])' "$1")
    case "$mesh" in
        2|4|8|2x4|4x2)
            CUDA_VISIBLE_DEVICES=$(seq -s, 0 "$((${mesh/x/*} - 1))")
            launch=(python -m torch.distributed.run --standalone --nproc-per-node="$((${mesh/x/*}))")
            ;;
        2x8)
            : "${NCCL_SOCKET_IFNAME:?select the socket interface on this EFA node}"
            export FI_PROVIDER=efa NCCL_DEBUG=INFO NCCL_DEBUG_FILE="$PWD/net.%h.%p"
            export LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$LD_LIBRARY_PATH"
            launch=(python -m torch.distributed.run --nnodes=2 --nproc-per-node=8
                    --node_rank="${NODE_RANK:?}" --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:?}")
            ;;
        *) echo "Unexpected inference mesh $mesh" >&2; exit 1 ;;
    esac
    export CUDA_VISIBLE_DEVICES
}

inference_baselines() {
    bash "$workload/execute.sh"
    cd gpu
    source ./env.sh
    inference_devices "../$1"
    export PYTHONPATH="$PWD/src:$PWD/../inputs/ap:$PWD/../inputs/titan:$PWD/../inputs/mcore:$PYTHONPATH"
    sha256sum rotary.pt >rotary.sha256
    status=0
}

run_baseline() {
    local arm=$1 rc=0
    shift
    mkdir "$arm"
    sha256sum --quiet -c rotary.sha256
    {
        date -u
        printf '%q ' "${launch[@]}" "$@"
        printf '\n'
        sha256sum "$1"
        "${launch[@]}" "$@" || rc=$?
        date -u
    } >"$arm/run.log" 2>&1
    echo "$rc" >"$arm/run.exit"
    if ((rc)); then
        echo "$arm failed. See $PWD/$arm/run.log" >&2
        status=1
    fi
}
