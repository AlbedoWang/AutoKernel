set -euxo pipefail
source env.sh
nr=$1
export CONFIG=$2 MODULE=$3
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCHFT_LIGHTHOUSE=http://localhost:29510
mkdir "nccl-$4"
export NCCL_DEBUG_FILE="$PWD/nccl-$4/net.%h.%p"
date -u
nvidia-smi --query-gpu=index,uuid,driver_version --format=csv,noheader
timeout -k 20 950 python -u -m torch.distributed.run --nnodes=2 --node_rank="$nr" --nproc_per_node=8 --master_addr=MASTER_PRIVATE_IP --master_port="$4" --role rank --tee 3 -m torchtitan.train --module "$MODULE" --config "$CONFIG"
date -u
nvidia-smi --query-gpu=index,uuid,driver_version --format=csv,noheader
