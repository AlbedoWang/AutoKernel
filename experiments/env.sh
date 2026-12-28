set -eu
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
site=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2} CUDNN_PATH=${CUDNN_PATH:-$site/nvidia/cudnn}
export PATH="$CUDA_HOME/bin:$PATH" PYTHONPATH="$root/src:$root/deps:$root/titan:$root/ap:$root/mcore"
export LD_LIBRARY_PATH="$CUDNN_PATH/lib:$site/nvidia/nccl/lib:$site/nvidia/cublas/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NVTE_CUDA_ARCHS=90 MAX_JOBS=32 NVCC_THREADS=3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8
export TORCHINDUCTOR_CACHE_DIR="$root/inductor" TRITON_CACHE_DIR="$root/triton" XDG_CACHE_HOME="$root/xdg" HF_HOME="$root/hf" TORCH_EXTENSIONS_DIR="$root/extensions"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0
