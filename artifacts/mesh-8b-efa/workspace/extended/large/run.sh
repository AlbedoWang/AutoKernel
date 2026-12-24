set -euxo pipefail
here=$PWD
cd "$HOME/ak-efa-env"
source base-env.sh
cd "$here"
export NCCL_DEBUG_FILE="$here/nccl.%h.%p.log"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version,memory.used --format=csv
timeout -k 20 1500 python -u -m torch.distributed.run --nnodes=2 --node_rank="$1" --nproc_per_node=8 --master_addr=MASTER_PRIVATE_IP --master_port=29622 profile_subgroups.py --out efa.jsonl --min_log 33 --max_log 33
date -u
