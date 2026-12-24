set -euxo pipefail
source env.sh
cd "eight/$1"
export PYTHONPATH="$PWD:$PYTHONPATH"
date -u
python -u -m torch.distributed.run --standalone --nproc_per_node=8 reference.py ak
date -u
