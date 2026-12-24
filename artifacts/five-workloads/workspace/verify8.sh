set -ex
source env.sh
export PYTHONPATH="$root/eight/src:$PYTHONPATH"
cd eight/verify
sha256sum *.py case.pkl.gz
python -m torch.distributed.run --standalone --nproc_per_node=8 verify.py "$1"
