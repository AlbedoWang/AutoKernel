set -ex
cd "$(dirname "$0")/.."
source env.sh
dir=$root/absorbed-20261223-0131
cd "$dir/FlashMLA"
date -u
git rev-parse HEAD
git submodule status --recursive
git status --short
test "$(git rev-parse HEAD)" = b7643bd54521f563b839b98289b5cd048c062ba2
export CPLUS_INCLUDE_PATH="$CUDA_HOME/include/cccl${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export FLASH_MLA_DISABLE_SM100=1
python setup.py bdist_wheel --dist-dir "$dir/wheel"
cd "$dir"
sha256sum wheel/*.whl
uv pip install --no-deps --target "$dir/extra" wheel/*.whl
export PYTHONPATH="$dir/extra:$PYTHONPATH"
python - <<'PY'
import torch
import flash_mla
from flash_mla import flash_mla_with_kvcache, get_mla_metadata
from megatron.core.transformer.attention import HAVE_FMLA
print('Native binding',torch.__version__,flash_mla.__file__,HAVE_FMLA)
assert HAVE_FMLA
PY
git -C FlashMLA diff --exit-code
date -u
