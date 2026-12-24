set -eux
source env.sh
n=$1
cd "$root/absorbed-20261223-0131/n$n/eight"
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((n-1))) PYTHONPATH="$PWD/src:$PYTHONPATH"
sha256sum -c frozen.sha256
sha256sum *.py src/autokernel/runtime/lib.py src/proto/ir_study/h100_anchor/execute.py
python -m torch.distributed.run --standalone --nproc_per_node=$n "$2.py" "$3"
