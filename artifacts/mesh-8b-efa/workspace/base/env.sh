set -euo pipefail
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
root=$PWD
export CUDA_HOME=/usr/local/cuda-13.2
export VIRTUAL_ENV="$root/training" PATH="$root/training/bin:$CUDA_HOME/bin:$PATH" PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8
export TORCHINDUCTOR_CACHE_DIR="$root/inductor" TRITON_CACHE_DIR="$root/triton" XDG_CACHE_HOME="$root/xdg" HF_HOME="$root/hf" TORCH_EXTENSIONS_DIR="$root/extensions"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
site=$VIRTUAL_ENV/lib/python3.12/site-packages
export LD_LIBRARY_PATH="$site/nvidia/cudnn/lib:$site/nvidia/nccl/lib:$site/nvidia/cublas/lib:/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$CUDA_HOME/lib64"
export NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0 NCCL_SOCKET_IFNAME='=enp71s0' NCCL_DEBUG=INFO FI_PROVIDER=efa
