#!/bin/bash
# D7 box init on a fresh DLAMI: the previous box's environment (h100_anchor/NOTES.md:226-234: torch 2.15.0+cu132,
# transformers 5.22.2), FA3 pinned to the commit the MLA proposal read, then box_setup.sh (HDIM64 / HDIMDIFF64 enabled).
set -x
unset LD_LIBRARY_PATH
export PATH=$HOME/.local/bin:$PATH
cd ~
date -u +INIT_START_%FT%TZ
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x ~/ak_env/bin/python ] || uv venv ~/ak_env --python /usr/bin/python3.12
uv pip install --python ~/ak_env/bin/python "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132
uv pip install --python ~/ak_env/bin/python "transformers==5.22.2"
[ -d ~/flash-attention ] || git clone -q https://github.com/Dao-AILab/flash-attention.git ~/flash-attention
git -C ~/flash-attention checkout -q c3d14b2d2a112236824c13106848dbfb73d10087
bash ~/box_setup.sh
~/ak_env/bin/python -c "import torch, flashinfer, transformers; print('VERSIONS torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), 'nccl', torch.cuda.nccl.version(), 'flashinfer', flashinfer.__version__, 'transformers', transformers.__version__)"
nvidia-smi --query-gpu=index,name,driver_version,clocks.max.sm --format=csv,noheader
date -u +INIT_END_%FT%TZ
