set -ex
source env.sh
cd "$1"
export PYTHONPATH="$root:$PWD/src:$PYTHONPATH"
sha256sum case.pkl.gz ../{c8-rotary.pt,four_run.py,four_inputs.py,ap_four.py}
mkdir "$3"
python -m torch.distributed.run --standalone --nproc_per_node=8 ../four_run.py "$3" "$2"
