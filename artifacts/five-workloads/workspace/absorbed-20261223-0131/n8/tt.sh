set -ex
source env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
dir=$(cd "$(dirname "$0")" && pwd)
export CONFIG="$1" MODULE="$2" PYTHONPATH="$dir:$root:$PYTHONPATH"
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCHFT_LIGHTHOUSE=http://localhost:29510
sha256sum "$dir/$MODULE.py" "$dir/tt_cases.py" titan/run_train.sh titan/torchtitan/{train,trainer,training_engine}.py
cd "$dir"
python -m torch.distributed.run --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint="localhost:0" --role rank --tee 3 -m torchtitan.train --module "$MODULE" --config "$CONFIG"
