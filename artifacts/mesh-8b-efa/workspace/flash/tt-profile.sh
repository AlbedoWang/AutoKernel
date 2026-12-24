set -euxo pipefail
source env.sh
nr=$1
export CONFIG=$2 MODULE=$3
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCHFT_LIGHTHOUSE=http://localhost:29510
mkdir "nccl-$4"
export NCCL_DEBUG_FILE="$PWD/nccl-$4/net.%h.%p"
date -u
nvidia-smi --query-gpu=index,uuid,driver_version --format=csv,noheader
out="$PWD/$5"
mkdir "$out"
timeout -k 20 950 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node --output="$out/replay" python -u -m torch.distributed.run --nnodes=2 --node_rank="$nr" --nproc_per_node=8 --master_addr=MASTER_PRIVATE_IP --master_port="$4" --role rank --tee 3 -m torchtitan.train --module "$MODULE" --config "$CONFIG"
date -u
nvidia-smi --query-gpu=index,uuid,driver_version --format=csv,noheader
nsys export --type sqlite --output "$out/replay.sqlite" "$out/replay.nsys-rep"
