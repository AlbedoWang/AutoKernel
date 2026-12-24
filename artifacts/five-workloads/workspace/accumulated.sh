set -ex
source env.sh
export PYTHONPATH="$root/eight/accumulated/src:$PYTHONPATH"
cd "eight/$1"
if [ "$1" = old ]; then
    sha256sum -c plan.sha256
    export PYTHONPATH="$PWD/src:$PYTHONPATH"
else
    sha256sum -c frozen.sha256
    sha256sum src/autokernel/runtime/lib.py src/proto/ir_study/h100_anchor/execute.py
fi
sha256sum *.py
python -m torch.distributed.run --standalone --nproc_per_node=8 "$2.py" ak
