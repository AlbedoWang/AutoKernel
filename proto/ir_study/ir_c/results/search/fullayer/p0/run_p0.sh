#!/bin/bash
# P0 on the box (from ~/ak, repo rsynced): NVLS probe with NCCL defaults (timeout 120 s, NCCL_DEBUG=INFO kept to
# nvls_probe_nccl.log), then the dependency inventory (env_inventory.log).  Under flock ~/.gpu.lock.
set -u
O=$HOME/p0_out; mkdir -p $O; cd ~/ak
unset LD_LIBRARY_PATH; export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0
{ date -u +%FT%TZ; nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
  systemctl is-active nvidia-fabricmanager; systemctl status nvidia-fabricmanager --no-pager | sed -n 1,6p; } > $O/box_state.log 2>&1
NCCL_DEBUG=INFO timeout 120 torchrun --nproc_per_node=8 -m proto.ir_study.ir_c.results.search.fullayer.p0.nvls_probe \
  > $O/nvls_probe_nccl.log 2>&1; echo "exit: $?" >> $O/nvls_probe_nccl.log
grep -h "^ok:\|^failed:\|NVLS\|nvls" $O/nvls_probe_nccl.log | sort | uniq -c | sort -rn | head -40 > $O/nvls_probe.log
python - > $O/env_inventory.log 2>&1 <<'PY'
import importlib, sys
print("python", sys.version.split()[0])
for name in ("torch", "triton", "torchtitan", "deepspeed", "flash_attn_interface", "flash_attn", "flashinfer", "transformers"):
    try:
        m = importlib.import_module(name)
        print(name, getattr(m, "__version__", "(no __version__)"), getattr(m, "__file__", ""))
    except Exception as e:
        print(name, "MISSING / FAILED:", type(e).__name__, str(e)[:200])
import torch
print("torch.version.cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "nccl", torch.cuda.nccl.version())
try:
    import torch.distributed._symmetric_memory as sm
    print("torch.distributed._symmetric_memory OK", [a for a in dir(sm) if not a.startswith("_")][:12])
except Exception as e:
    print("torch.distributed._symmetric_memory FAILED:", type(e).__name__, str(e)[:200])
PY
echo done > $O/DONE
