# Shared by the single-node C4 and C7 runs. Derive every launch from the frozen mesh.
inference_devices() {
    local ranks
    ranks=$(python - "$1" <<'PY'
import json, math, sys
with open(sys.argv[1]) as f:
    mesh = json.load(f)["plan"]["mesh"]
print(math.prod(size for _, size in mesh))
PY
    )
    case "$ranks" in
        2|4|8) ;;
        *) echo "Expected a single-node plan on 2, 4 or 8 GPUs." >&2; exit 1 ;;
    esac
    CUDA_VISIBLE_DEVICES=$(seq -s, 0 "$((ranks - 1))")
    export CUDA_VISIBLE_DEVICES
    launch=(python -m torch.distributed.run --standalone --nproc-per-node="$ranks")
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
