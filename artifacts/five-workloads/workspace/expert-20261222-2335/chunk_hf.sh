set -ex
source env.sh
dir=$(cd "$(dirname "$0")" && pwd)
cd "$1"
export PYTHONPATH="$PWD:$PWD/metered:$PYTHONPATH"
mkdir "$dir/$2"
sha256sum ap_run.py metered/autokernel/workloads/deepseek_torch.py "$dir/inspect_chunk_hf.py" "$dir/ap_chunk_hf.py" rotary.pt cache.pt
python -m torch.distributed.run --standalone --nproc_per_node=8 "$dir/inspect_chunk_hf.py" "$dir/$2"
