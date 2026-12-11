#!/bin/bash
# One-time setup of an 8xH100 DLAMI box for the ak/ GPU runs (PLAN_next §14 first GPU batch).
#   ~/ak        the repo (rsync from the local tree before running this)
#   ~/ak_env    uv venv: torch (CUDA 13.x wheel), numpy, flashinfer (absorbed-MLA leaf), FlashAttention-3 (soft-capped leaf)
#   ~/cutlass   CUTLASS v3.9.2 headers (AK_CUTLASS=~/cutlass/include, the generated GEMM / attention kernels)
# Logs to ~/box_setup.log; FA3 builds last (long) into ~/fa3_build.log.  Re-runnable: finished steps are skipped.
set -x
unset LD_LIBRARY_PATH                 # the DLAMI's CUDA libs on LD_LIBRARY_PATH break torch's cuDNN
export PATH=$HOME/.local/bin:$PATH
cd ~
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x ~/ak_env/bin/python ] || uv venv ~/ak_env --python /usr/bin/python3.12
PY=~/ak_env/bin/python
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}
$PY -c "import torch" 2>/dev/null || uv pip install --python $PY torch --index-url $TORCH_INDEX
uv pip install --python $PY numpy ninja packaging setuptools wheel psutil pytest
$PY -c "import flashinfer" 2>/dev/null || uv pip install --python $PY flashinfer-python
[ -d ~/cutlass ] || git clone -q --depth 1 --branch v3.9.2 https://github.com/NVIDIA/cutlass.git ~/cutlass
$PY -c "import torch, flashinfer; print('ENV', torch.__version__, torch.version.cuda, flashinfer.__version__, torch.cuda.device_count(), torch.backends.cudnn.version())"
echo BASE_DONE
# FlashAttention-3 (hopper/): flash_attn_interface, used by runtime/lib._fa3 / _fa3_qv
if ! $PY -c "import flash_attn_interface" 2>/dev/null; then
  [ -d ~/flash-attention ] || git clone -q https://github.com/Dao-AILab/flash-attention.git ~/flash-attention
  cd ~/flash-attention/hopper
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  $PY -m pip --version >/dev/null 2>&1 || uv pip install --python $PY pip
  # ninja must be on PATH (else torch's extension build compiles the ~450 instantiations one by one); bf16 forward
  # only, the head dims runtime/dispatch.fa3_head_dims_fit declares -- TorchTitan's build (h100_anchor/
  # native_baselines/install_fa3_titan.sh: VARLEN, HDIM192, HDIMDIFF192 built), the same binary on both sides
  export PATH=$HOME/ak_env/bin:$PATH MAX_JOBS=${MAX_JOBS:-96}
  for f in BACKWARD FP16 FP8 SM80 HDIM96 HDIM256 LOCAL PAGEDKV SPLIT APPENDKV CLUSTER; do
    export FLASH_ATTENTION_DISABLE_$f=TRUE
  done
  echo "FA3_COMMIT $(git -C ~/flash-attention log -1 --format="%H %cd")"; echo "FA3_FLAGS $(env | grep FLASH_ATTENTION_DISABLE | sort | tr "\n" " ")"; t0=$(date +%s); date -u +FA3_BUILD_START_%FT%TZ
  $PY -m pip install --no-build-isolation -v . > ~/fa3_build.log 2>&1 && echo FA3_DONE || echo FA3_FAILED
  echo "FA3_BUILD_SECONDS $(( $(date +%s) - t0 ))"
fi
cd ~                                  # (in hopper/ the source flash_attn_3/, without _C, shadows the installed package)
$PY -c "import flash_attn_interface; print('FA3 ok')" && echo FA3_OK || echo FA3_FAILED
echo SETUP_DONE
