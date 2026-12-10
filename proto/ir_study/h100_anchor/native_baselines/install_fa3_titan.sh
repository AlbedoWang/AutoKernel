#!/bin/bash
# P3 (coordinator 2026-12-10: FA3 into titan_env, TorchTitan's required dependency for its default varlen attention on
# SM90, torchtitan/tools/utils.py get_cuda_flash_attention_impl): FlashAttention-3 (hopper/) from the same commit
# c3d14b2 as ak_env's, built in a separate copy (~/flash-attention-titan; ak_env's build in ~/flash-attention untouched)
# and installed into ~/titan_env only.  The disables are ak_env's (box_setup.sh) less the three TorchTitan's varlen path
# needs: VARLEN; HDIMDIFF192 (the q/k 192, v 128 kernels of C6's naive MLA); HDIM192, because flash_api_stable.cpp
# dispatches the 192/128 kernel only inside #ifndef FLASHATTENTION_DISABLE_HDIM192 (which also builds 192/192).
# Forward only (BACKWARD stays disabled).  Run under the GPU lock (CPU-heavy: keeps it off anyone's timing).
# Logs: ~/native_envs/fa3_titan_build.log (full), ~/native_envs/fa3_titan.txt (commit, flags, seconds, import check).
set -u
unset LD_LIBRARY_PATH
L=$HOME/native_envs; mkdir -p $L
SRC=$HOME/flash-attention-titan
PY=$HOME/titan_env/bin/python
{
  [ -d $SRC ] || cp -a $HOME/flash-attention $SRC
  cd $SRC/hopper && rm -rf build *.egg-info
  echo "FA3_COMMIT $(git -C $SRC log -1 --format='%H %cd')"
  echo "FA3_SRC_STATUS $(git -C $SRC status --short | tr '\n' ' ')"
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PATH=$HOME/titan_env/bin:$HOME/.local/bin:$PATH MAX_JOBS=${MAX_JOBS:-96}
  for f in BACKWARD FP16 FP8 SM80 HDIM96 HDIM256 LOCAL PAGEDKV SPLIT APPENDKV CLUSTER; do
    export FLASH_ATTENTION_DISABLE_$f=TRUE
  done
  echo "FA3_FLAGS $(env | grep FLASH_ATTENTION_DISABLE | sort | tr '\n' ' ')"
  echo "FA3_ENABLED_VS_AK_ENV VARLEN HDIM192 HDIMDIFF192"
  t0=$(date +%s); echo "FA3_BUILD_START $(date -u +%FT%TZ)"
  uv pip install --python $PY --no-build-isolation -v . > $L/fa3_titan_build.log 2>&1 && echo FA3_DONE || echo FA3_FAILED
  echo "FA3_BUILD_SECONDS $(( $(date +%s) - t0 ))"
  cd $HOME
  $PY -c 'import flash_attn_interface, importlib.metadata as m; print("FA3_IMPORT_OK", flash_attn_interface.__file__, m.version("flash_attn_3"))'
} > $L/fa3_titan.txt 2>&1
