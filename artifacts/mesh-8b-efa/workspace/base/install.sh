set -euo pipefail
set -x
umask 077
export UV_CACHE_DIR="$PWD/cache"
python3 -m pip install --target "$PWD/tools" --disable-pip-version-check uv
uv=$PWD/tools/bin/uv
"$uv" venv --python /usr/bin/python3 training
"$uv" pip install --python training/bin/python 'torch==2.15.0+cu132' --index-url https://download.pytorch.org/whl/cu132
"$uv" pip install --python training/bin/python -c installed.txt transformers==5.22.2 numpy==2.5.5 ninja einops apache-tvm-ffi psutil scipy packaging setuptools wheel
"$uv" pip freeze --python training/bin/python >actual.txt
