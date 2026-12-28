#!/usr/bin/env bash
# Run from the prepared directory on one idle 8-GPU host with the training venv active.
set -euo pipefail
run_dir=$(pwd -P)
sha256sum --quiet -c code.sha256
site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/usr/local/cuda-13.2 PATH="/usr/local/cuda-13.2/bin:$PATH"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0

environment() {
    date -u
    hostname
    uname -a
    python -V
    nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu,driver_version,power.limit,clocks.max.sm --format=csv
    nvidia-smi topo -m
    python -c 'import torch,numpy; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version(), numpy.__version__)'
    python -c 'import importlib.metadata as m; print("\n".join(sorted(d.name+"=="+d.version for d in m.distributions())))'
}

measure() (
    local variant=$1 directory=$2 status=run.exit
    mkdir "$directory"
    cd "$directory"
    if [[ $variant == blocks ]]; then status=exit; fi
    trap 'rc=$?; date -u >end; echo "$rc" >"$status"' EXIT
    date -u >start
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv >gpu
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    if [[ $variant == backward ]]; then
        # The original trace and input loader expect a sibling tt-raw and a layers cwd.
        cp -a "$run_dir/code/backward/." .
        source ./env.sh
        environment >environment.log 2>&1
        ln -s "$run_dir/tt-raw" tt-raw
        (
            python -u rotary.py
            mkdir layers
            cd layers
            CUDA_VISIBLE_DEVICES='' python ../trace.py
            timeout 360 python -m torch.distributed.run --standalone --nproc-per-node=8 ../native_four.py .
        ) >raw.log 2>&1
    else
        export PYTHONPATH="$run_dir/code/$variant" CUDA_MODULE_LOADING=EAGER TRITON_CACHE_DIR="$PWD/cache"
        export LD_LIBRARY_PATH="$site/nvidia/cudnn/lib:$site/nvidia/cu13/lib:$site/nvidia/nccl/lib:$CUDA_HOME/lib64"
        environment >environment.log 2>&1
        timeout 360 python -m torch.distributed.run --standalone --nproc_per_node=8 \
            -m autokernel.baselines.llama_tp --mode prefill --model "$3" --plan tp \
            --ar nccl --kernels plain --batch 8 --seq "$4" >raw.log 2>&1
        grep '"status": "OK", "finite": true' raw.log
    fi
)

if [[ $# == 0 ]]; then set -- fixed blocks context; fi
for study in "$@"; do
    case "$study" in
        fixed)
            mkdir fixed
            mkdir fixed/single
            measure fixed fixed/measurement 8b 1024
            measure single fixed/single/measurement 8b 1024
            ;;
        blocks)
            mkdir blocks
            mkdir blocks/gpu
            (
                cd blocks/gpu
                trap 'echo "$?" >run.exit' EXIT
                for model in 8b 70b; do
                    for seq in 256 1024 4096; do
                        measure blocks "$model-$seq" "$model" "$seq"
                    done
                done
                cp 8b-256/environment.log .
            )
            ;;
        context)
            sha256sum --quiet -c code/backward/dense-data.sha256
            mkdir context
            measure context context/context-70b-1024 70b 1024
            measure spatial context/spatial-8b-1024 8b 1024
            measure spatial context/spatial-70b-1024 70b 1024
            measure groups context/groups-8b-1024 8b 1024
            measure backward context/backward-70b-c8
            ;;
        *)
            echo "Expected fixed, blocks or context. Received $study." >&2
            exit 2
            ;;
    esac
done
