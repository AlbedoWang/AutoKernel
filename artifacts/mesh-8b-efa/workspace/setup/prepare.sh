set -euxo pipefail
source env.sh
mkdir -p logs
date -u
sha256sum -c titan.sha256
mkdir titan && tar xzf titan.tgz -C titan --strip-components=1
uv pip install --python "$VIRTUAL_ENV/bin/python" --target "$root/deps" --no-deps -r missing.txt
uv pip freeze --target "$root/deps" >logs/deps.txt
python -c 'import torch,autoparallel,torchtitan,flash_attn_interface,tt_cases; print(torch.__version__,torchtitan.__file__)'
( cd eight && head -2 data.sha256 | sha256sum -c - && OMP_NUM_THREADS=16 python -u data.py && sha256sum tokenizer.json data.json weights.pt rotary.pt tokens.pt >actual.sha256 && diff data.sha256 actual.sha256 )
OMP_NUM_THREADS=16 python -u tt_export.py
bash tt_shard.sh
date -u
