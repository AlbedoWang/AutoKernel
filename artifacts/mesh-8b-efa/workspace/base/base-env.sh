source env.sh
export UV_CACHE_DIR="$root/cache" PIP_CACHE_DIR="$root/cache/pip"
export VIRTUAL_ENV="$root/extra" PATH="$root/extra/bin:$root/tools/bin:$PATH"
export CUDNN_PATH="$site/nvidia/cudnn" CPLUS_INCLUDE_PATH="$CUDA_HOME/include/cccl:$site/nvidia/cudnn/include:$site/nvidia/nccl/include"
export CPATH="$CPLUS_INCLUDE_PATH" CXXFLAGS=-g0 CFLAGS=-g0
export MAX_JOBS=40 NVCC_THREADS=2 NVTE_CUDA_ARCHS=90 FLASH_MLA_DISABLE_SM100=1
export PYTHONPATH="$root/ap:$root/mcore:$PYTHONPATH"
export LD_LIBRARY_PATH="$root/extra/lib/python3.12/site-packages/transformer_engine/wheel_lib:$LD_LIBRARY_PATH"
