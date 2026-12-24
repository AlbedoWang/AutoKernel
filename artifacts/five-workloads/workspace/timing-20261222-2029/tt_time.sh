set -ex
source env.sh
folder=$(cd "$(dirname "$0")" && pwd)
export CONFIG="$1" MODULE=tt_time PYTHONPATH="$folder:$root:$PYTHONPATH"
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCHFT_LIGHTHOUSE=http://localhost:29510
sha256sum "$folder/tt_time.py" tt_cases.py titan/run_train.sh titan/torchtitan/{train,trainer,training_engine}.py
python -m torch.distributed.run --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint="localhost:0" --role rank --tee 3 -m torchtitan.train --module "$MODULE" --config "$CONFIG"
