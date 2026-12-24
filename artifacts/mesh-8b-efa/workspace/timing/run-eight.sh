set -euxo pipefail
source env.sh
nr=$1
cd "eight/$2"
export PYTHONPATH="$PWD:$PYTHONPATH" NCCL_DEBUG_FILE="$root/nccl-$5/net.%h.%p"
mkdir "$root/nccl-$5"
date -u
nvidia-smi --query-gpu=index,uuid,driver_version --format=csv,noheader
timeout -k 20 2000 python -u -m torch.distributed.run --nnodes=2 --node_rank="$nr" --nproc_per_node=8 --master_addr=MASTER_PRIVATE_IP --master_port="$5" --role rank --tee 3 benchmark.py "$3" "$4"
date -u
nvidia-smi --query-gpu=index,uuid,driver_version --format=csv,noheader
