# Source from execute.sh in the corresponding completed CPU run directory.
source "$(dirname "$0")/../../../frozen.sh"
mkdir gpu
run=$PWD
exec >gpu/run.log 2>&1
trap 'status=$?; date -u; echo "$status" >"$run/gpu/run.exit"' EXIT
date -u
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.used --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cp -R src gpu/
cp "$examples_dir/env.sh" gpu/
cd gpu
source ./env.sh
python -c 'import torch, transformers, flash_attn_interface as fa; print(torch.__version__, transformers.__version__, torch.cuda.nccl.version(), fa.__file__)'
launch=(python -m torch.distributed.run --standalone --nproc-per-node=8)
