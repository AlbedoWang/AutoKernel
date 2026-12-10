#!/bin/bash
# P3 prerequisite (user, 2026-12-10: "可以安装到各自独立的 env 里"): torchtitan and deepspeed, each in its own uv venv,
# with the SAME torch as ~/ak_env (2.15.0+cu132) so the only difference between arms is the system under test.
# A dependency that needs a different torch makes the install fail loudly (constraint file), never a silent upgrade.
# Logs: ~/native_envs/{titan,ds}_install.log, ~/native_envs/inventory.log.  CPU only (no GPU lock).
set -x
unset LD_LIBRARY_PATH
export PATH=$HOME/.local/bin:$PATH
L=$HOME/native_envs; mkdir -p $L; cd ~
IDX=https://download.pytorch.org/whl/cu132
echo "torch==2.15.0" > $L/constraints.txt
for e in titan ds; do
  [ -x ~/${e}_env/bin/python ] || uv venv ~/${e}_env --python /usr/bin/python3.12
  uv pip install --python ~/${e}_env/bin/python "torch==2.15.0" --index-url $IDX > $L/${e}_torch.log 2>&1
  uv pip install --python ~/${e}_env/bin/python numpy ninja packaging setuptools wheel psutil "transformers==5.22.2" >> $L/${e}_torch.log 2>&1
done
# torchtitan: upstream main (commit recorded), installed against the pinned torch
[ -d ~/torchtitan ] || git clone -q https://github.com/pytorch/torchtitan.git ~/torchtitan
echo "TORCHTITAN_COMMIT $(git -C ~/torchtitan log -1 --format='%H %cd')" > $L/titan_install.log
uv pip install --python ~/titan_env/bin/python -c $L/constraints.txt --index-url https://pypi.org/simple \
  --extra-index-url $IDX -e ~/torchtitan >> $L/titan_install.log 2>&1; echo "TITAN_INSTALL_EXIT $?" >> $L/titan_install.log
# deepspeed: PyPI release, ops JIT-built on demand (DS_BUILD_OPS unset), against the pinned torch
uv pip install --python ~/ds_env/bin/python -c $L/constraints.txt --index-url https://pypi.org/simple \
  --extra-index-url $IDX deepspeed > $L/ds_install.log 2>&1; echo "DS_INSTALL_EXIT $?" >> $L/ds_install.log
{
for e in titan ds; do
  echo "== ${e}_env"
  ~/${e}_env/bin/python - <<'PY'
import importlib, sys
print("python", sys.version.split()[0])
for name in ("torch", "triton", "torchtitan", "deepspeed", "transformers"):
    try:
        m = importlib.import_module(name)
        print(name, getattr(m, "__version__", "(no __version__)"))
    except Exception as e:
        print(name, "MISSING / FAILED:", type(e).__name__, str(e)[:300])
import torch
print("torch.version.cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "nccl", torch.cuda.nccl.version())
checks = {
    "torchtitan llama3": "torchtitan.models.llama3",
    "torchtitan deepseek_v3": "torchtitan.models.deepseek_v3",
    "torchtitan llama3 parallelize": "torchtitan.models.llama3.infra.parallelize",
    "deepspeed DistributedAttention": "deepspeed.sequence.layer",
    "torch symmetric_memory": "torch.distributed._symmetric_memory",
}
for k, mod in checks.items():
    try:
        importlib.import_module(mod)
        print("OK", k, mod)
    except Exception as e:
        print("FAIL", k, mod, type(e).__name__, str(e)[:300])
PY
done
} > $L/inventory.log 2>&1
echo DONE > $L/DONE
