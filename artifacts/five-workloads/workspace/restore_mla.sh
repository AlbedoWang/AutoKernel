set -ex
source env.sh
cd "$1"
export PYTHONPATH="$PWD/metered:$PYTHONPATH"
sha256sum rotary.pt cache.pt ap1/solution.json ap1/parallel.py ap_measure.py
mkdir "$2"
python -m torch.distributed.run --standalone --nproc_per_node=8 ap_measure.py "$2"
