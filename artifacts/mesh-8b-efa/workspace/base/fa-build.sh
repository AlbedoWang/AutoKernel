set -euxo pipefail
umask 077
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$PWD/training/bin:$CUDA_HOME/bin:$PATH" VIRTUAL_ENV="$PWD/training" UV_CACHE_DIR="$PWD/cache"
mkdir flash
cd flash
git init -q
git fetch -q --depth 1 https://github.com/Dao-AILab/flash-attention.git c3d14b2d2a112236824c13106848dbfb73d10087
git checkout -q FETCH_HEAD
git submodule update --init --depth=1 csrc/cutlass
cd hopper
test "$(cat ../../install.exit)" = 0
for f in FP16 FP8 SM80 HDIM96 HDIM256 LOCAL PAGEDKV SPLIT APPENDKV CLUSTER;do export FLASH_ATTENTION_DISABLE_$f=TRUE;done
export MAX_JOBS=64 NVCC_THREADS=2 FLASH_ATTENTION_FORCE_BUILD=TRUE
../../tools/bin/uv pip install --python "$VIRTUAL_ENV/bin/python" --no-build-isolation -v .
cd ../..
training/bin/python -c 'import flash_attn_interface;print(flash_attn_interface.__file__)'
