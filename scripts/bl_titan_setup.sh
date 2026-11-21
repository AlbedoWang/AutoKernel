#!/bin/bash
# TorchTitan baseline environment on the 8xH100 box (EVAL_SPEC §6 tier 3; autokernel/baselines/titan_bench.py):
#   ~/bl/env_titan   uv venv: torch 2.15.0 + torchtitan 0.4.0 (the agent experiment's pairing)
#   FA3 with backward (flash_attn_interface: TorchTitan's varlen attention on Hopper), bf16, head dim 128, varlen --
#   built from ~/flash-attention (scripts/box_setup.sh clones it) in its own copy ~/bl/flash-attention, 48 jobs (the
#   box may be measuring meanwhile).  Re-runnable.  Logs: ~/bl_titan_setup.log, ~/bl/fa3_titan_build.log.
set -x
unset LD_LIBRARY_PATH
export PATH=$HOME/.local/bin:$PATH
mkdir -p ~/bl
[ -x ~/bl/env_titan/bin/python ] || uv venv -q ~/bl/env_titan --python /usr/bin/python3.12
PY=~/bl/env_titan/bin/python
$PY -c "import torchtitan" 2>/dev/null || uv pip install -q --python $PY torch==2.15.0 torchtitan==0.4.0 numpy
(cd ~ && $PY -c "import flash_attn_interface, flash_attn_3._C") 2>/dev/null && { echo FA3_TITAN_OK; exit 0; }
export PATH=$HOME/bl/env_titan/bin:$PATH CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} MAX_JOBS=${MAX_JOBS:-48}
[ -d ~/flash-attention ] || git clone -q https://github.com/Dao-AILab/flash-attention.git ~/flash-attention
[ -d ~/bl/flash-attention ] || cp -r ~/flash-attention ~/bl/flash-attention
$PY -m pip --version >/dev/null 2>&1 || uv pip install --python $PY pip ninja packaging setuptools wheel
for f in FP16 FP8 SM80 HDIM64 HDIM96 HDIM192 HDIM256 HDIMDIFF64 HDIMDIFF192 PAGEDKV SPLIT APPENDKV SOFTCAP CLUSTER; do
  export FLASH_ATTENTION_DISABLE_$f=TRUE
done
(cd ~/bl/flash-attention/hopper && rm -rf build && $PY -m pip install --no-build-isolation -v . > ~/bl/fa3_titan_build.log 2>&1)
# (checked from $HOME: inside hopper/ the source package flash_attn_3/ shadows the installed one)
(cd ~ && $PY -c "import flash_attn_interface, flash_attn_3._C; print('FA3_TITAN_OK')")
