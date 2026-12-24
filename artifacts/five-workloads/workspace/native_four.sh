set -ex
source env.sh
cd "$1"
export PYTHONPATH="$root:$PWD/metered:$PYTHONPATH"
sha256sum case.pkl.gz ../{c8-rotary.pt,native_four.py,native_inputs.py,ap_measure.py,central.py}
mkdir "$3"
python -m torch.distributed.run --standalone --nproc_per_node=8 ../native_four.py "$3" "$2" "${4:-}"
