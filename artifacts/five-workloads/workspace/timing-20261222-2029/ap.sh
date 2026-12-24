set -ex
source env.sh
folder=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$root/eight/src:$folder:$PYTHONPATH"
mkdir "$folder/$1"
cd "$folder/$1"
cp "$root/eight/verify/case.pkl.gz" .
sha256sum ../{measure,trainstep,benchmark,meta}.py case.pkl.gz
python -m torch.distributed.run --standalone --nproc_per_node=8 ../benchmark.py ap
cmp ap-trace.txt "$root/eight/verify/ap-trace.txt"
cmp ap-graph.txt "$root/eight/verify/ap-graph.txt"
