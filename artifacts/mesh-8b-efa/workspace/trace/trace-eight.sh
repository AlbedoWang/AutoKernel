set -euxo pipefail
source env.sh
nr=$1
cd "eight/$2"
out="$root/$4"
mkdir "$out"
export PYTHONPATH="$root/profile-8b:$PWD:$PYTHONPATH" NCCL_DEBUG_FILE="$out/net.%h.%p"
nvidia-smi --query-gpu=index,uuid,driver_version --format=csv,noheader
date -u
nsys --version
timeout -k 20 700 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node --output="$out/replay" python -u -m torch.distributed.run --nnodes=2 --node_rank="$nr" --nproc_per_node=8 --master_addr=MASTER_PRIVATE_IP --master_port="$3" --role rank --tee 3 "$root/profile-8b/benchmark.py" ak time
date -u
nsys export --type sqlite --output "$out/replay.sqlite" "$out/replay.nsys-rep"
