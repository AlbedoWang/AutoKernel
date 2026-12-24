set -ex
source env.sh
cd "$1"
export PYTHONPATH="$root:$PWD/metered:$PYTHONPATH"
sha256sum ../{ap_verify.py,ap_boundaries.py,four_inputs.py,native_inputs.py} "$2/placement.json"
mkdir observed
python -m torch.distributed.run --standalone --nproc_per_node=8 ../ap_verify.py observed "$2"
